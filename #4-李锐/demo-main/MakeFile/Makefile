#指定编译器
CC = gcc

#编译选项
CFLAGS = -g -O2 -Wall -Werror


# TODO

hello: hello.o add.o mu.o
	gcc -o hello hello.o add.o mu.o
hello.o: hello.c include/hello.h include/add.h include/mul.h 
	gcc -c hello.c -Iinclude
add.o: lib/add.c include/add.h include/mul.h include/add.h \
 include/hello.h
	gcc -c lib/add.c -Iinclude
mu.o: lib/mu.c include/mul.h include/add.h include/mul.h \
 include/hello.h
	gcc -c lib/mu.c -Iinclude
clean:
	rm -f hello.exe hello.o add.o mu.o

.PHONY: clean
