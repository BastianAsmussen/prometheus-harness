# One line per id given.
. ./lib.sh
report() {
  for id in "$@"; do
    echo "$id: $(fetch_user "$id")"
  done
}
