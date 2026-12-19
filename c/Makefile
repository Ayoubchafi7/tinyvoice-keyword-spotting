CC = cc
CFLAGS = -std=c99 -O2 -Wall -Wextra -Wpedantic
LDLIBS = -lm

all: mfcc_demo

mfcc_demo: mfcc_demo.c mfcc.c mfcc.h
	$(CC) $(CFLAGS) -o $@ mfcc_demo.c mfcc.c $(LDLIBS)

test_mfcc: test_mfcc.c mfcc.c mfcc.h
	$(CC) $(CFLAGS) -o $@ test_mfcc.c mfcc.c $(LDLIBS)

test: test_mfcc
	./test_mfcc

clean:
	rm -f mfcc_demo test_mfcc

.PHONY: all test clean
