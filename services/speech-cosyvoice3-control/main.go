package main

import (
	"log"
	"net/http"
	"os"

	"github.com/verdantflarehub/verdantflare-app-speech/internal/operatorcontrol"
)

func newCosyVoice3Server() *operatorcontrol.Server {
	spec := operatorcontrol.CosyVoice3Spec()
	if envID := os.Getenv("VF_APP_ID"); envID != "" {
		spec.AppID = envID
	}
	srv := operatorcontrol.NewServer(spec)
	srv.Runtime = operatorcontrol.NewDefaultRuntimeForwarder(spec.AppID)
	return srv
}

func main() {
	srv := newCosyVoice3Server()
	addr := os.Getenv("LISTEN_ADDR")
	if addr == "" {
		addr = ":8080"
	}
	log.Printf("%s-control listening on %s", srv.Spec.AppID, addr)
	if err := http.ListenAndServe(addr, srv); err != nil {
		log.Fatal(err)
	}
}
