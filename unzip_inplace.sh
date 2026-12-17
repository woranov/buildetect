find "${1:-dataset/images}" -type f -name '*.zip' -execdir sh -c '
    dir="${1%.zip}"
    mkdir -p "$dir" \
    && unzip -o "$1" -d "$dir"
  ' _ {} \;
