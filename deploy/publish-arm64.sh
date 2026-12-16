#!/usr/bin/env bash
set -euo pipefail
registry=$1
revision=$2
[[ $revision =~ ^[a-f0-9]{40}$ && $(git rev-parse HEAD) == "$revision" ]]
widget=$(git rev-parse HEAD:packages/splattie-widget)
[[ $(git -C packages/splattie-widget rev-parse HEAD) == "$widget" ]]
[[ ! -e arm64.json ]]
tmp=$(mktemp -d)
trap 'rm -f "$tmp/web" "$tmp/backend" "$tmp/push"; rmdir "$tmp"' EXIT

verify() {
    local expected=nextjs
    if [[ $1 == backend ]]; then expected=65532:65532; fi
    docker image inspect "$2" | jq -eS --arg user "$expected" '
        .[0] | select(.Os=="linux" and .Architecture=="arm64" and .Config.User==$user)
        | select(.RootFS.Layers | length>0) | {Config, RootFS}'
}

for service in web backend; do
    verify "$service" "$registry/splattie-$service:$revision-arm64" >"$tmp/$service"
done
for service in web backend; do
    image="$registry/splattie-$service"
    docker push "$image:$revision-arm64" | tee "$tmp/push"
    digest=$(awk '/digest: sha256:/ {print $3}' "$tmp/push")
    [[ $digest =~ ^sha256:[0-9a-f]{64}$ ]]
    docker pull --platform linux/arm64 "$image@$digest"
    verify "$service" "$image@$digest" | cmp "$tmp/$service" -
    printf '%s\n' "$image@$digest" >"$tmp/$service"
done
jq -n --arg revision "$revision" --arg widget "$widget" \
    --arg web "$(<"$tmp/web")" --arg backend "$(<"$tmp/backend")" \
    '{revision:$revision,widget:$widget,web:$web,backend:$backend}' >arm64.json
