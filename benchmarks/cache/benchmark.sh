#!/usr/bin/env bash
set -eux

if [ $# -ne 2 ]
then
	echo Usage $0 numssd gpuid && exit 1
fi

# Cache and dataset capacities are expressed directly in bytes.
P=4096
R=0 #1 random 0 sequential
G=2
B=64
D=1024
Q=135
PTR=1
G=$2

CTRLS=$1
for ((C=1; C<=$CTRLS; C++))
do
    echo "++++++++++++++++++ $C Controllers ++++++++++++++++++"
    for T in 1024 2048 4096 8192 16384 32768 65536 131072 262144 524288 1048576 2097152 4194304 8388608
    do
        echo "------------------ $T Threads ------------------"
        ./bin/nvm-cache-bench -k $C \
            --scan_bytes $((T / 32 * P)) \
            --cache_bytes $((1024 * 1024 * 2 * P)) \
            --dataset_bytes 68719476736 \
            -P $P -t $T -b $B -d $D -q $Q -T $PTR --gpu=$G -r $R
    done
done
