#import <Foundation/Foundation.h>
#include "manifest_loader.hpp"

namespace recavsr {

namespace {

std::string to_std(NSString* s) {
    return s ? std::string(s.UTF8String) : std::string();
}

void parse_tensor_list(NSArray* arr, std::unordered_map<std::string, TensorDesc>& out) {
    if (![arr isKindOfClass:[NSArray class]]) return;
    out.reserve(arr.count);
    for (NSDictionary* item in arr) {
        if (![item isKindOfClass:[NSDictionary class]]) continue;
        TensorDesc td;
        td.name = to_std(item[@"name"]);
        td.dtype = to_std(item[@"dtype"]);
        td.offset = [item[@"offset"] unsignedLongLongValue];
        td.abs_offset = [item[@"abs_offset"] unsignedLongLongValue];
        td.bytes = [item[@"bytes"] unsignedLongLongValue];
        NSArray* shape = item[@"shape"];
        if ([shape isKindOfClass:[NSArray class]]) {
            for (NSNumber* d in shape) {
                td.shape.push_back(d.longLongValue);
            }
        }
        out.emplace(td.name, std::move(td));
    }
}

}  // namespace

bool load_package_manifest(const std::string& json_path, PackageManifest& out, std::string& err) {
    @autoreleasepool {
        NSString* nsPath = [NSString stringWithUTF8String:json_path.c_str()];
        NSError* nsErr = nil;
        NSData* data = [NSData dataWithContentsOfFile:nsPath options:0 error:&nsErr];
        if (!data) {
            err = nsErr ? to_std(nsErr.localizedDescription) : "Failed to read manifest.json";
            return false;
        }
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&nsErr];
        if (![obj isKindOfClass:[NSDictionary class]]) {
            err = nsErr ? to_std(nsErr.localizedDescription) : "Invalid manifest JSON root";
            return false;
        }
        NSDictionary* root = (NSDictionary*)obj;
        out = PackageManifest{};
        out.format = to_std(root[@"format"]);
        out.version = [root[@"version"] unsignedIntValue];
        out.quant_mode = to_std(root[@"quant_mode"]);
        out.group_size = [root[@"group_size"] unsignedIntValue];
        out.total_bytes = [root[@"total_bytes"] unsignedLongLongValue];
        out.sha256 = to_std(root[@"sha256"]);

        NSDictionary* mcfg = root[@"model_config"];
        if ([mcfg isKindOfClass:[NSDictionary class]]) {
            out.num_layers = [mcfg[@"num_layers"] unsignedIntValue];
            out.num_attention_heads = [mcfg[@"num_attention_heads"] unsignedIntValue];
            out.attention_head_dim = [mcfg[@"attention_head_dim"] unsignedIntValue];
            out.ffn_dim = [mcfg[@"ffn_dim"] unsignedIntValue];
            out.in_channels = [mcfg[@"in_channels"] unsignedIntValue];
            out.out_channels = [mcfg[@"out_channels"] unsignedIntValue];
            out.norm_eps = [mcfg[@"eps"] floatValue];

            NSDictionary* router = mcfg[@"static_kv_router"];
            if ([router isKindOfClass:[NSDictionary class]]) {
                NSDictionary* anchor = router[@"anchor"];
                if ([anchor isKindOfClass:[NSDictionary class]]) {
                    out.anchor_capacity = [anchor[@"capacity_latents"] unsignedIntValue];
                    out.anchor_initial_index = [anchor[@"initial_index"] unsignedIntValue];
                    out.anchor_stride = [anchor[@"stride_latents"] unsignedIntValue];
                }
                NSArray* actions = router[@"layer_actions"];
                if ([actions isKindOfClass:[NSArray class]]) {
                    for (NSString* a in actions) {
                        out.layer_actions.push_back(to_std(a));
                    }
                }
            }
        }

        NSArray* layers = root[@"layers"];
        if ([layers isKindOfClass:[NSArray class]]) {
            out.layers.reserve(layers.count);
            for (NSDictionary* ld in layers) {
                LayerManifest lm;
                lm.layer_index = [ld[@"layer_index"] unsignedIntValue];
                lm.quant_type = to_std(ld[@"quant_type"]);
                lm.group_size = [ld[@"group_size"] unsignedIntValue];
                lm.file_offset = [ld[@"file_offset"] unsignedLongLongValue];
                lm.byte_size = [ld[@"byte_size"] unsignedLongLongValue];
                parse_tensor_list(ld[@"tensors"], lm.tensors);
                out.layers.push_back(std::move(lm));
            }
        }

        NSDictionary* fdec = root[@"flashdecoder"];
        if ([fdec isKindOfClass:[NSDictionary class]]) {
            out.flashdecoder.file_offset = [fdec[@"file_offset"] unsignedLongLongValue];
            out.flashdecoder.byte_size = [fdec[@"byte_size"] unsignedLongLongValue];
            parse_tensor_list(fdec[@"tensors"], out.flashdecoder.tensors);
        }

        NSDictionary* st = root[@"static_assets"];
        if ([st isKindOfClass:[NSDictionary class]]) {
            out.static_assets.file_offset = [st[@"file_offset"] unsignedLongLongValue];
            out.static_assets.byte_size = [st[@"byte_size"] unsignedLongLongValue];
            parse_tensor_list(st[@"tensors"], out.static_assets.tensors);
        }
        return true;
    }
}

}  // namespace recavsr
