cmake_minimum_required(VERSION 3.10)
project(HelloProject C)

include_directories(MakeFile/include)



add_executable(hello
    MakeFile/hello.c
    MakeFile/lib/add.c
    MakeFile/lib/mu.c
)
