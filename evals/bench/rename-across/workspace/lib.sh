# Users, from a file of `id name` lines.
fetch_user() {
  grep "^$1 " users.txt | cut -d' ' -f2-
}
