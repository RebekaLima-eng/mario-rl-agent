#!/usr/bin/env bash
set -euo pipefail

if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    printf '%s\n' 'O jogo base desta integração requer Linux x86_64.' >&2
    exit 1
fi

game_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
temp_dir=$(mktemp -d -- "$game_dir/.smb1r.XXXXXXXX")
trap 'rm -rf -- "$temp_dir"' EXIT

release='https://github.com/JHDev2006/Super-Mario-Bros.-Remastered-Public/releases/download/1.1-stable/Linux.zip'
checksum='12ec2413735b8fc83ce85084ec126852b1f922559cd013d27b109d2463b5bcd7'
files=(
    SMB1R.x86_64
    SMB1R.pck
    libdiscord_game_sdk.so
    libdiscord_game_sdk_binding.so
    libgodotgif.linux.template_release.x86_64.so
)

curl --fail --location --retry 2 --output "$temp_dir/Linux.zip" "$release"
(cd -- "$temp_dir" && printf '%s  Linux.zip\n' "$checksum" | sha256sum --check)
unzip -q "$temp_dir/Linux.zip" "${files[@]}" -d "$temp_dir"

for file in "${files[@]}"; do
    target="$game_dir/$file"
    if [[ -e "$target" || -L "$target" ]] && ! cmp -s -- "$temp_dir/$file" "$target"; then
        printf 'Já existe um arquivo diferente em %s. Mova-o para instalar a versão 1.1-stable.\n' "$target" >&2
        exit 1
    fi
done

chmod +x -- "$temp_dir/SMB1R.x86_64"
for file in "${files[@]}"; do
    mv --no-clobber --no-target-directory -- "$temp_dir/$file" "$game_dir/$file"
done
chmod +x -- "$game_dir/SMB1R.x86_64"
printf 'Remastered 1.1-stable pronto em %s. Coloque sua ROM .nes nesta pasta.\n' "$game_dir"
