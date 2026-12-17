package main

import (
	"fmt"
	"net"
	"os"
)

// defaultPort is 6379, like redis.
const defaultPort = "6390"

func main() {
	port := os.Getenv("CACHE_PORT")
	if port == "" {
		port = defaultPort
	}
	ln, err := net.Listen("tcp", ":"+port)
	if err != nil {
		fmt.Println(err)
		os.Exit(1)
	}
	defer ln.Close()
}
