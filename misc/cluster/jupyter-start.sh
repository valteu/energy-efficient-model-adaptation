#!/bin/bash

# Default port and token
DEFAULT_PORT=12345
DEFAULT_TOKEN="TB7v06yeoGFftTIVxFfH"

# Parse the optional port and token flags
PORT=$DEFAULT_PORT
TOKEN=$DEFAULT_TOKEN
while [[ "$#" -gt 0 ]]; do
  case $1 in
    -p|--port)
      PORT=$2
      shift # past argument
      shift # past value
      ;;
    -t|--token)
      TOKEN=$2
      shift # past argument
      shift # past value
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

# Extract hostname with domain
NODENAME=$(hostname)
DOMAIN="delab.i.hpi.de"
FULL_HOSTNAME="$NODENAME.$DOMAIN"

# Construct and print the formatted URL before starting the server
FORMATTED_URL="http://$FULL_HOSTNAME:$PORT/tree?token=$TOKEN"
echo -e "\n\033[1;32m################################################################\033[0m"
echo -e "\033[1;32m#   Your Jupyter Notebook / Kernel is accessible at:     \033[0m"
echo -e "\033[1;32m# \033[0m"
echo -e "\033[1;32m#   $FORMATTED_URL                              \033[0m"
echo -e "\033[1;32m# \033[0m"
echo -e "\033[1;32m################################################################\033[0m\n"

# Start Jupyter Notebook server in the foreground with a predefined token
exec jupyter notebook --allow-root --ip=0.0.0.0 --port=$PORT --NotebookApp.token=$TOKEN
