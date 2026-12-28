import Foundation
import SwiftUI

enum AppLanguage: String, CaseIterable, Identifiable {
    case system = "system"
    case zhHans = "zh-Hans"
    case en = "en"
    case fr = "fr"
    case de = "de"
    case ja = "ja"
    case ko = "ko"
    case es = "es"
    case pt = "pt"
    case ar = "ar"

    var id: String { rawValue }

    /// Native display name (endonym) so users can always recognize their own language.
    var nativeName: String {
        switch self {
        case .system: return L10n.tr("settings.language.system")
        case .zhHans: return "简体中文"
        case .en: return "English"
        case .fr: return "Français"
        case .de: return "Deutsch"
        case .ja: return "日本語"
        case .ko: return "한국어"
        case .es: return "Español"
        case .pt: return "Português"
        case .ar: return "العربية"
        }
    }

    var isRTL: Bool {
        self == .ar
    }

    /// Resolve a system preferred language identifier (e.g. "zh-Hans-CN", "pt-BR", "ar-SA")
    /// to one of the 9 supported app languages.
    static func resolveSystemLanguage(preferredLanguages: [String] = Locale.preferredLanguages) -> AppLanguage {
        for identifier in preferredLanguages {
            let normalized = identifier.lowercased()
            if normalized.hasPrefix("zh") { return .zhHans }
            if normalized.hasPrefix("en") { return .en }
            if normalized.hasPrefix("fr") { return .fr }
            if normalized.hasPrefix("de") { return .de }
            if normalized.hasPrefix("ja") { return .ja }
            if normalized.hasPrefix("ko") { return .ko }
            if normalized.hasPrefix("es") { return .es }
            if normalized.hasPrefix("pt") { return .pt }
            if normalized.hasPrefix("ar") { return .ar }
        }
        return .en
    }
}

@MainActor
final class LanguageManager: ObservableObject {
    static let shared = LanguageManager()

    private static let storageKey = "app_selected_language"
    private static let bundleLock = NSLock()
    nonisolated(unsafe) private static var _activeBundle: Bundle = .main

    @Published var selectedLanguage: AppLanguage {
        didSet {
            UserDefaults.standard.set(selectedLanguage.rawValue, forKey: Self.storageKey)
            Self.updateActiveBundle(for: selectedLanguage)
        }
    }

    private init() {
        let saved = UserDefaults.standard.string(forKey: Self.storageKey)
        let initial = saved.flatMap(AppLanguage.init(rawValue:)) ?? .system
        self.selectedLanguage = initial
        Self.updateActiveBundle(for: initial)
    }

    var effectiveLanguage: AppLanguage {
        selectedLanguage == .system ? AppLanguage.resolveSystemLanguage() : selectedLanguage
    }

    var locale: Locale {
        Locale(identifier: effectiveLanguage.rawValue)
    }

    var layoutDirection: LayoutDirection {
        effectiveLanguage.isRTL ? .rightToLeft : .leftToRight
    }

    nonisolated static var currentBundle: Bundle {
        bundleLock.lock()
        defer { bundleLock.unlock() }
        return _activeBundle
    }

    nonisolated private static func updateActiveBundle(for language: AppLanguage) {
        let effective = (language == .system) ? AppLanguage.resolveSystemLanguage() : language
        let resolvedBundle: Bundle
        if let path = Bundle.main.path(forResource: effective.rawValue, ofType: "lproj"),
           let bundle = Bundle(path: path) {
            resolvedBundle = bundle
        } else if let path = Bundle.main.path(forResource: "en", ofType: "lproj"),
                  let bundle = Bundle(path: path) {
            resolvedBundle = bundle
        } else {
            resolvedBundle = .main
        }
        bundleLock.lock()
        _activeBundle = resolvedBundle
        bundleLock.unlock()
    }
}

/// Thread-safe localization helper that respects the user's in-app language selection.
enum L10n {
    nonisolated static func tr(_ key: String) -> String {
        LanguageManager.currentBundle.localizedString(forKey: key, value: nil, table: nil)
    }

    nonisolated static func tr(_ key: String, _ args: CVarArg...) -> String {
        let format = tr(key)
        return String(format: format, arguments: args)
    }
}
