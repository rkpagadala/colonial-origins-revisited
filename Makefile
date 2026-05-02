# Reproduces the full analysis end-to-end.
#
#   make all      Run every script in sequence (about 30 seconds total).
#   make iv       Run only the IV horse race + structural test.
#   make n61      Run only the AJR-64 country deep dive.
#   make global   Run only the global panel.
#   make clean    Remove generated findings (data files preserved).

PY ?= python3

.PHONY: all iv n61 global clean

all: iv n61 global

iv:
	$(PY) scripts/iv_2sls_avexpr.py

n61:
	$(PY) scripts/n61_deep_dive.py

global:
	$(PY) scripts/global_panel.py

clean:
	rm -f findings/*.json
	rm -f data/colonial_country_table_n61.csv
	rm -f data/global_country_table.csv
