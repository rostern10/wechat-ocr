.PHONY: build run test lint logs down clean shell

build:
	docker compose build

run:
	docker compose up -d

test:
	docker compose exec app pytest tests/ -v

logs:
	docker compose logs -f app

down:
	docker compose down

clean:
	docker compose down -v
	rm -rf models/

shell:
	docker compose exec app bash
