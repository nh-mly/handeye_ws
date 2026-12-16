PYTHON ?= python3
export PYTHONPATH := $(CURDIR)/src:$(PYTHONPATH)

.PHONY: test test-cpp build-calibrate clean

test:
	$(PYTHON) -m pytest -q tests

build-calibrate:
	tools/build_calibrate.sh

clean:
	rm -rf build .pytest_cache .cache

test-cpp:
	g++ -std=c++20 -O2 \
	  -Ivendor/armgs/include -Ivendor/armgs/src -I/usr/include/eigen3 -I.cache \
	  vendor/armgs/src/hand_eye_detail.cpp \
	  vendor/armgs/tests/jacobian.cpp \
	  vendor/armgs/tests/support.cpp \
	  -o .cache/jacobian_test
	.cache/jacobian_test
	g++ -std=c++20 -O2 \
	  -Ivendor/armgs/include -Ivendor/armgs/src -I/usr/include/eigen3 -I.cache \
	  vendor/armgs/src/hand_eye.cpp \
	  vendor/armgs/src/hand_eye_detail.cpp \
	  vendor/armgs/tests/robust.cpp \
	  vendor/armgs/tests/support.cpp \
	  -o .cache/robust_test
	.cache/robust_test
