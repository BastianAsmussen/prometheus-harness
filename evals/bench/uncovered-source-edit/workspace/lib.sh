#!/bin/sh
# Small helpers the greeting scripts source.

add() {
  echo $(($1 + $2))
}

greet() {
  echo "Hello, $1!"
}
