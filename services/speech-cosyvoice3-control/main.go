package main

import (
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
	srv.LeaseProxy = operatorcontrol.NewLeaseProxyFromEnv(spec.AppID, os.Getenv)
	return srv
}

func main() {
	operatorcontrol.RunMain(newCosyVoice3Server())
}
