run:
	set -a && source .env && uvicorn main:app --port 8082