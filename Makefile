PYTHON ?= python3
export PYTHONPATH := $(CURDIR)/src:$(PYTHONPATH)

.PHONY: test build-calibrate clean

test:
	$(PYTHON) -m pytest -q tests

build-calibrate:
	tools/build_calibrate.sh

clean:
	rm -rf build .pytest_cache .cache
