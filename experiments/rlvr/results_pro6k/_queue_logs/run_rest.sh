#!/bin/bash
source /root/autodl-tmp/env.sh
cd /root/autodl-tmp/rlvr || exit 1
python -u pro6k_par.py > /root/autodl-tmp/queue_s56.log 2>&1
rc=$?
echo "=== pro6k_par exit rc=$rc at $(date) ===" >> /root/autodl-tmp/queue_s56.log
if [ $rc -eq 0 ] && [ -f /root/autodl-tmp/QUEUE_DONE ]; then
    tar czf /root/autodl-tmp/out_all.tgz --exclude="*.pt" -C /root/autodl-tmp/out .
    touch /root/autodl-tmp/PACKED_DONE
    echo "=== PACKED_DONE at $(date), auto-shutdown fuse 15m ===" >> /root/autodl-tmp/queue_s56.log
    for i in $(seq 1 180); do
        [ -f /root/autodl-tmp/PULLED_DONE ] && break
        [ -f /root/autodl-tmp/CANCEL_SHUTDOWN ] && exit 0
        sleep 5
    done
    echo "=== Executing /usr/bin/shutdown at $(date) ===" >> /root/autodl-tmp/queue_s56.log
    /usr/bin/shutdown
fi
