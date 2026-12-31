#!/usr/bin/env bash
# Portable SenseVoiceSmall Q8 starter. No system install or audio upload.
set -euo pipefail
umask 077

usage() {
    echo 'Usage: bash transcribe.sh [--binary PATH] [--hub hf|modelscope] [--offline] [--srt FILE] [--] [AUDIO]'
    echo '       bash transcribe.sh [--binary PATH] [--hub hf|modelscope] [--offline] --serve [--port PORT]'
    echo 'Use --binary PATH for a trusted local llama-funasr-sensevoice build instead of the release.'
    echo 'Serve on 127.0.0.1:8000 with Python 3.10+ and no extra packages. Press Ctrl+C to stop.'
}
die() { printf 'FunASR: %s\n' "$*" >&2; exit 1; }

here=$(CDPATH= cd -P -- "$(dirname -- "$0")" && pwd)
hub=hf
offline=0
serve=0
port=
output=
bin=
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --hub) (( $# > 1 )) || die 'Specify hf or modelscope.'; hub=$2; shift 2 ;;
        --binary)
            (( $# > 1 )) && [[ -n "$2" ]] || die 'Supply a path to llama-funasr-sensevoice.'
            bin=$2
            [[ "$bin" = /* ]] || bin="$PWD/$bin"
            shift 2 ;;
        --offline) offline=1; shift ;;
        --serve) serve=1; shift ;;
        --port)
            (( $# > 1 )) && [[ "$2" =~ ^[1-9][0-9]{0,4}$ ]] && (( $2 <= 65535 )) ||
                die 'Specify a port from 1 to 65535.'
            port=$2; shift 2 ;;
        --srt)
            (( $# > 1 )) && [[ -n "$2" ]] || die 'Supply a new .srt file name.'
            output=$2; shift 2 ;;
        --) shift; break ;;
        -*) usage >&2; exit 2 ;;
        *) break ;;
    esac
done
(( $# <= 1 )) || die 'Use one recording at a time.'
case "$hub" in hf|modelscope) ;; *) die 'Unknown hub. Choose hf or modelscope.' ;; esac
if (( serve )); then
    [[ -z "$output" && $# == 0 ]] || die 'Use --serve without --srt or a recording.'
    server="$here/server/funasr_gguf_server.py"
    [[ -f "$server" ]] || die 'Missing HTTP server. Extract the complete starter folder.'
    python3 -IBS -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null ||
        die 'Local server mode requires Python 3.10 or newer on PATH as python3.'
    audio=
else
    [[ -z "$port" ]] || die '--port requires --serve.'
    audio="$here/sample.wav"
    if (( $# )); then
        audio=$1
    elif [[ ! -f "$audio" && -f "$here/tests/sample.wav" ]]; then
        audio="$here/tests/sample.wav"
    fi
    [[ -f "$audio" && -r "$audio" && -s "$audio" ]] || die "Missing or empty audio: $audio"
    [[ "$audio" = /* ]] || audio="$PWD/$audio"
fi
if [[ -n "$output" ]]; then
    [[ "$output" = /* ]] || output="$PWD/$output"
    [[ ! -e "$output" && ! -L "$output" ]] || die "Refusing to overwrite $output"
    [[ -d "$(dirname "$output")" ]] || die "Output folder does not exist."
fi

# Only the downloaded binaries have release-specific platform requirements.
if [[ -n "$bin" ]]; then
    [[ -f "$bin" && -x "$bin" ]] || die "Cannot execute local binary: $bin"
else
    case "$(uname -s)/$(uname -m)" in
        Linux/x86_64)
            platform=linux-x64
            asset=536126537
            digest=779967de1c528c2be966bcc47f246e7d3e6fcdb748d9491263062f4120f35e52 ;;
        Linux/aarch64|Linux/arm64)
            platform=linux-arm64
            asset=536126534
            digest=7bca29cfa3c9a08e235a62212ca9e00f6656e59a8f07078966a2bfda1e5aa1f9 ;;
        Darwin/arm64)
            platform=macos-arm64
            asset=536126538
            digest=bda59474202b887190f59d25b7b42c714469efae71276072c12fa0a38de68792
            version=$(sw_vers -productVersion)
            [[ ${version%%.*} -ge 26 ]] || die 'This prebuilt runtime targets macOS 26+. Use --binary with a local build.' ;;
        *) die 'Use Linux x86_64/arm64 or Apple silicon. Windows users can download FunASR.exe from the deployment page.' ;;
    esac
    if [[ "$platform" = linux-* ]]; then
        version=$(getconf GNU_LIBC_VERSION 2>/dev/null || true)
        if [[ "$version" =~ ^glibc[[:space:]]+([0-9]+)\.([0-9]+) ]]; then
            (( BASH_REMATCH[1] > 2 || (BASH_REMATCH[1] == 2 && BASH_REMATCH[2] >= 38) )) ||
                die "Found $version. The release needs glibc 2.38+. Use --binary with a local build or try https://www.funasr.com/tools/sensevoice/"
        fi
    fi
fi
if command -v sha256sum >/dev/null; then
    hash=(sha256sum)
elif command -v shasum >/dev/null; then
    hash=(shasum -a 256)
else
    die 'Install sha256sum or shasum to verify downloads.'
fi

cache="$here/funasr-cache"
[[ ! -L "$cache" ]] || die 'Choose a writable folder without a symlink at funasr-cache.'
mkdir -p "$cache"
tmp=$(mktemp -d "$cache/.run.XXXXXXXX")
out_tmp=
cleanup() {
    rm -rf "$tmp"
    if [[ -n "$out_tmp" ]]; then rm -f "$out_tmp"; fi
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

# Use a local file argument, never a user-supplied URL. The runtime decodes
# WAV/MP3/FLAC directly. Other common recorder formats need local FFmpeg.
case "$audio" in
    *.[mM]4[aA]|*.[mM][pP]4|*.[aA][aA][cC]|*.[oO][gG][gG]|*.[oO][pP][uU][sS]|*.[wW][eE][bB][mM]|*.[mM][oO][vV]|*.[mM][kK][vV])
        command -v ffmpeg >/dev/null || die 'Install FFmpeg for this format or supply WAV, MP3 or FLAC.'
        # Some demuxers log a premature end but still exit successfully.
        if ! ffmpeg -nostdin -v error -xerror -n -protocol_whitelist file -i "$audio" \
                -vn -ac 1 -ar 16000 -c:a pcm_s16le "$tmp/input.wav" 2>"$tmp/decode.log" ||
                [[ -s "$tmp/decode.log" ]]; then
            cat "$tmp/decode.log" >&2
            die 'Audio decoding failed. Check that the recording is complete.'
        fi
        audio="$tmp/input.wav" ;;
esac

verify() {
    local sum
    sum=$("${hash[@]}" < "$1") || return 1
    [[ "${sum%% *}" = "$2" ]]
}

# Keep only verified files. Leave a damaged or user-supplied cache intact.
fetch() {
    local name=$1 expected=$2 url=$3 target="$cache/$1"
    if [[ -e "$target" || -L "$target" ]]; then
        [[ -f "$target" && ! -L "$target" ]] && verify "$target" "$expected" ||
            die "Invalid cached $name. Move it out of funasr-cache and retry."
        return
    fi
    (( ! offline )) || die "Offline mode needs $name. Run once online first."
    printf 'Downloading %s\n' "$name" >&2
    local opts=(-q -fL --proto '=https' --proto-redir '=https' --connect-timeout 15 --retry 2 -o "$tmp/$name")
    if ! curl "${opts[@]}" "$url"; then
        [[ $# == 4 ]] || die "Download failed for $name. Check the connection or change --hub."
        curl "${opts[@]}" -H 'Accept: application/octet-stream' "$4"
    fi
    verify "$tmp/$name" "$expected" || die "SHA-256 mismatch for $name."
    ln "$tmp/$name" "$target" || die "Could not cache $name. Check the folder and retry."
}

if [[ -z "$bin" ]]; then
    archive="funasr-llamacpp-$platform.tar.gz"
    fetch "$archive" "$digest" \
        "https://github.com/modelscope/FunASR/releases/download/runtime-llamacpp-v0.2.6/$archive" \
        "https://api.github.com/repos/modelscope/FunASR/releases/assets/$asset"
    tar --no-same-owner -xzf "$cache/$archive" -C "$tmp" ./llama-funasr-sensevoice
    bin="$tmp/llama-funasr-sensevoice"
fi
# v0.2.6 prints usage and exits 1 on --help. Check the loader before fetching weights.
rc=0
probe=$("$bin" --help 2>&1) || rc=$?
[[ $rc == 1 && "$probe" == usage:*sensevoice.gguf* ]] ||
    die "Cannot start llama-funasr-sensevoice. Check the binary, libraries and execute permissions. $probe"

if [[ "$hub" == hf ]]; then
    base=https://huggingface.co/FunAudioLLM
    asr=90c1c61912018b70ada0fcc024ea24aca62f2e63
    vad=6840bae4c5c92ee8c04faaf4db23dd0105098d7f
else
    base=https://modelscope.cn/models/FunAudioLLM
    asr=6f13884973ec2d74b57d2ffdb65f67c95614786f
    vad=f04fc3013641c8d59c156e2cbf171c1ad596f74d
fi
fetch sensevoice-small-q8.gguf 4ae45c94422de949b387e2e0fb10d7e14e4c42c69db30c3444ecc7d4b844b7c5 \
    "$base/SenseVoiceSmall-GGUF/resolve/$asr/sensevoice-small-q8.gguf"
fetch fsmn-vad.gguf 1270f2559c495f4e7b6e739541151027d360761a3fda43fc147034f5719f5479 \
    "$base/fsmn-vad-GGUF/resolve/$vad/fsmn-vad.gguf"

if (( serve )); then
    port=${port:-8000}
    # Stop the worker before the EXIT trap removes its runtime and upload directory.
    python3 -IBS -u "$server" --host 127.0.0.1 --port "$port" --model-id sensevoice \
        --binary "$bin" --model "$cache/sensevoice-small-q8.gguf" \
        --vad "$cache/fsmn-vad.gguf" --work-dir "$tmp" &
    worker=$!
    stop_server() {
        kill -TERM "$worker" 2>/dev/null || true
        wait "$worker" 2>/dev/null || true
        exit 0
    }
    trap stop_server INT TERM HUP
    wait "$worker"
    exit 0
fi

args=(-m "$cache/sensevoice-small-q8.gguf" --vad "$cache/fsmn-vad.gguf" -a "$audio")
if [[ -n "$output" ]]; then args+=(--srt); fi
"$bin" "${args[@]}" > "$tmp/result"
grep -q '[^[:space:]]' "$tmp/result" || die 'No speech detected. No output file created.'
if [[ -n "$output" ]]; then
    out_tmp=$(mktemp "$(dirname "$output")/.subtitle.XXXXXXXX")
    cat "$tmp/result" > "$out_tmp"
    ln "$out_tmp" "$output"
    printf 'Saved %s\n' "$output" >&2
else
    cat "$tmp/result"
fi
