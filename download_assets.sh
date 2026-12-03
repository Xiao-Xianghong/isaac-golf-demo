#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

fetch() {
    local url="$1" target="$2"
    if [[ -s "$target" ]]; then
        return
    fi
    mkdir -p -- "$(dirname -- "$target")"
    curl --fail --show-error --location --retry 3 --retry-all-errors --output "$target.partial" "$url"
    mv -- "$target.partial" "$target"
}

asset_root=golf_demo_gt_policy/assets/flexiv_rizon4
asset_source="${ISAACSIM_ASSET_ROOT:-https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1}"
nvidia_assets="${asset_source%/}/Isaac/Robots/Flexiv/Rizon4"
if [[ -d "$nvidia_assets" ]]; then
    mkdir -p -- "$asset_root/configuration"
    cp -- "$nvidia_assets/flexiv_rizon4.usd" "$asset_root/flexiv_rizon4.usd"
    cp -- "$nvidia_assets/configuration/flexiv_rizon4_robot_schema.usd" "$asset_root/configuration/flexiv_rizon4_robot_schema.usd"
else
    fetch "$nvidia_assets/flexiv_rizon4.usd" "$asset_root/flexiv_rizon4.usd"
    fetch "$nvidia_assets/configuration/flexiv_rizon4_robot_schema.usd" "$asset_root/configuration/flexiv_rizon4_robot_schema.usd"
fi

sam_code=third_party/sam2
sam_commit=2b90b9f5ceec907a1c18123530e92e794ad901a4
if [[ ! -f "$sam_code/sam2/configs/sam2.1/sam2.1_hiera_t.yaml" ]]; then
    mkdir -p -- "$sam_code"
    git -C "$sam_code" init -q
    git -C "$sam_code" fetch -q --depth 1 https://github.com/facebookresearch/sam2.git "$sam_commit"
    git -C "$sam_code" checkout -q --detach FETCH_HEAD
fi
fetch https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt models/sam2.1_hiera_tiny.pt

dino=https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71
for file in config.json preprocessor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json vocab.txt model.safetensors; do
    fetch "$dino/$file" "models/grounding-dino-tiny/$file"
done
printf 'Scene assets and vision models are ready.\n'
