# Source from the shell scripts under reproduce/ to load the repository's .env
# (machine-specific locations; see .env.example). Variables already exported win.
_contrasted_root="${CONTRASTED_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [[ -f "$_contrasted_root/.env" ]]; then
  while IFS='=' read -r _key _value || [[ -n $_key ]]; do
    _key="${_key#export }"
    [[ $_key =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    [[ -n ${!_key:-} ]] || export "$_key=$_value"
  done < "$_contrasted_root/.env"
fi
export CONTRASTED_SHM="${CONTRASTED_SHM:-/dev/shm}"
unset _contrasted_root _key _value
