// Package server answers HTTP requests.
package server

import (
	"errors"
	"net/http"
)

// ErrNotReady is returned before Start has finished.
var ErrNotReady = errors.New("not ready")

const (
	defaultPort = 8080
	maxBodySize = 1 << 20
)

// Server holds the routes.
type Server struct {
	routes map[string]http.Handler
}

type (
	// Middleware wraps a handler.
	Middleware func(http.Handler) http.Handler

	Store[T any] interface {
		Get(key string) (T, error)
	}
)

// ParseHTTPHeader reads one header line.
func ParseHTTPHeader(line string) (string, error) {
	return line, nil
}

// Handle registers a route.
func (s *Server) Handle(path string, h http.Handler) {
	s.routes[path] = h
}

func (c cache[T]) Get(key string) (T, error) {
	return c.items[key], ErrNotReady
}
