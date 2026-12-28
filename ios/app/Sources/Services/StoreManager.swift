import Foundation
import StoreKit
import os

/// Manages the one-time non-consumable Pro purchase (2x & 4x super-resolution) via StoreKit 2.
@MainActor
final class StoreManager: ObservableObject {
    nonisolated private static let logger = Logger(subsystem: "com.guanzhe.framesharp", category: "store")

    /// App Store Connect Non-Consumable Product ID.
    /// Team-wide IAP Product IDs must be globally unique across separate app records.
    #if os(macOS)
    static let proLifetimeProductID = "com.guanzhe.framesharp.mac.pro.lifetime"
    #else
    static let proLifetimeProductID = "com.guanzhe.framesharp.pro.lifetime"
    #endif
    static let fallbackDisplayPrice = "$9.99"

    @Published private(set) var product: Product?
    @Published private(set) var isProUnlocked: Bool = false
    @Published private(set) var isLoadingProduct: Bool = false
    @Published private(set) var isPurchasing: Bool = false
    @Published private(set) var isRestoring: Bool = false
    @Published var errorMessage: String?
    @Published var statusMessage: String?

    private var transactionListener: Task<Void, Never>?

    #if DEBUG
    private static let debugUnlockPro = ProcessInfo.processInfo.environment["RECAVSR_UNLOCK_PRO"] == "1"
    #endif

    var displayPrice: String {
        product?.displayPrice ?? Self.fallbackDisplayPrice
    }

    init() {
        #if DEBUG
        if Self.debugUnlockPro {
            isProUnlocked = true
            Self.logger.info("DEBUG override: RECAVSR_UNLOCK_PRO=1 enabled")
            return
        }
        #endif
        transactionListener = listenForTransactions()
        Task {
            await loadProduct()
            await refreshEntitlements()
        }
    }

    deinit {
        transactionListener?.cancel()
    }

    func canUse(scale: SRScale) -> Bool {
        !scale.requiresPro || isProUnlocked
    }

    func loadProduct() async {
        guard !isLoadingProduct else { return }
        isLoadingProduct = true
        defer { isLoadingProduct = false }

        do {
            let products = try await Product.products(for: [Self.proLifetimeProductID])
            if let pro = products.first(where: { $0.id == Self.proLifetimeProductID }) {
                self.product = pro
                Self.logger.info("Loaded StoreKit product: \(pro.id, privacy: .public) (\(pro.displayPrice, privacy: .public))")
            } else {
                Self.logger.warning("StoreKit returned no product for \(Self.proLifetimeProductID, privacy: .public)")
            }
        } catch {
            Self.logger.error("Failed to load StoreKit product: \(error.localizedDescription, privacy: .public)")
        }
    }

    func refreshEntitlements() async {
        #if DEBUG
        if Self.debugUnlockPro {
            isProUnlocked = true
            return
        }
        #endif
        var unlocked = false
        for await verification in Transaction.currentEntitlements {
            do {
                let transaction = try checkVerified(verification)
                if transaction.productID == Self.proLifetimeProductID && transaction.revocationDate == nil {
                    unlocked = true
                }
            } catch {
                Self.logger.error("Unverified entitlement ignored: \(error.localizedDescription, privacy: .public)")
            }
        }
        isProUnlocked = unlocked
    }

    @discardableResult
    func purchasePro() async -> Bool {
        guard !isPurchasing else { return false }
        errorMessage = nil
        statusMessage = nil

        if product == nil {
            await loadProduct()
        }

        guard let product else {
            errorMessage = L10n.tr("iap.error.product_unavailable")
            return false
        }

        isPurchasing = true
        defer { isPurchasing = false }

        do {
            let result = try await product.purchase()
            switch result {
            case .success(let verification):
                let transaction = try checkVerified(verification)
                await transaction.finish()
                await refreshEntitlements()
                if isProUnlocked {
                    statusMessage = L10n.tr("iap.status.unlocked")
                }
                return isProUnlocked

            case .userCancelled:
                return false

            case .pending:
                statusMessage = L10n.tr("iap.status.pending")
                return false

            @unknown default:
                return false
            }
        } catch {
            Self.logger.error("Purchase failed: \(error.localizedDescription, privacy: .public)")
            errorMessage = L10n.tr("iap.error.purchase_failed")
            return false
        }
    }

    func restorePurchases() async {
        guard !isRestoring else { return }
        errorMessage = nil
        statusMessage = nil
        isRestoring = true
        defer { isRestoring = false }

        do {
            try await AppStore.sync()
            await refreshEntitlements()
            if isProUnlocked {
                statusMessage = L10n.tr("iap.status.restored")
            } else {
                statusMessage = L10n.tr("iap.status.nothing_to_restore")
            }
        } catch {
            Self.logger.error("Restore failed: \(error.localizedDescription, privacy: .public)")
            errorMessage = L10n.tr("iap.error.restore_failed")
        }
    }

    private func listenForTransactions() -> Task<Void, Never> {
        Task.detached { [weak self] in
            for await verification in Transaction.updates {
                guard let self else { return }
                do {
                    let transaction = try Self.verifyTransaction(verification)
                    await transaction.finish()
                    await self.refreshEntitlements()
                } catch {
                    Self.logger.error("Transaction update verification failed: \(error.localizedDescription, privacy: .public)")
                }
            }
        }
    }

    private func checkVerified<T>(_ result: VerificationResult<T>) throws -> T {
        try Self.verifyTransaction(result)
    }

    nonisolated private static func verifyTransaction<T>(_ result: VerificationResult<T>) throws -> T {
        switch result {
        case .unverified(_, let error):
            throw error
        case .verified(let signed):
            return signed
        }
    }
}
