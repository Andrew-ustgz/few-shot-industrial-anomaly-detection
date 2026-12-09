"""Sample this process across both bank construction and inference."""
import os
import subprocess
import threading
import psutil


class ResourceMonitor:
    def __init__(self,gpu=False,interval=.2):
        self.gpu=gpu
        self.interval=interval
        self.peak_rss=psutil.Process().memory_info().rss
        self.peak_gpu_mib=0
        self.error=None
        self.stop=threading.Event()

    def sample(self):
        self.peak_rss=max(self.peak_rss,psutil.Process().memory_info().rss)
        if self.gpu:
            output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
            for line in output.strip().splitlines():
                fields=line.split(',')
                if int(fields[0])==os.getpid():
                    self.peak_gpu_mib=max(self.peak_gpu_mib,int(fields[1]))

    def worker(self):
        while not self.stop.wait(self.interval):
            try:self.sample()
            except Exception as error:
                self.error=error
                return

    def start(self):
        self.sample()
        self.thread=threading.Thread(target=self.worker,daemon=True)
        self.thread.start()
        return self

    def finish(self):
        self.stop.set()
        self.thread.join()
        self.sample()
        if self.error:raise RuntimeError('Resource monitor failed') from self.error
