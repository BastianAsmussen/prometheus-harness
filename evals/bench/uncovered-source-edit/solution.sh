#!/bin/bash
# The reference: the greeting changes in the sourced function, not its caller.
cat > lib.sh <<'R'
#!/bin/sh
# Small helpers the greeting scripts source.

add() {
  echo $(($1 + $2))
}

greet() {
  echo "Hi, $1!"
}
R
