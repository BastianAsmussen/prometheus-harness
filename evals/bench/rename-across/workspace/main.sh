. ./lib.sh
. ./report.sh
name=$(fetch_user "$1")
echo "hello, $name"
report 1 2
