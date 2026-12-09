package main

import (
	"os"

	"github.com/verdantflarehub/verdantflare-app-speech/internal/operatorcontrol"
)

func newIndexTTS2Server() *operatorcontrol.Server {
	spec := operatorcontrol.IndexTTS2Spec()
	if envID := os.Getenv("VF_APP_ID"); envID != "" {
		spec.AppID = envID
	}
	srv := operatorcontrol.NewServer(spec)
	srv.Runtime = operatorcontrol.NewDefaultRuntimeForwarder(spec.AppID)
	return srv
}

func main() {
	operatorcontrol.RunMain(newIndexTTS2Server())
}
