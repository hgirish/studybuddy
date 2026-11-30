#!/bin/bash
# Deploy if changes are in v1-basic-chatbot, vercel config, or scripts
# Exit 1 = proceed with build, Exit 0 = skip build
git diff HEAD^ HEAD --name-only | grep -qE "^v1-basic-chatbot/|^vercel\.json|^scripts/" && exit 1 || exit 0
