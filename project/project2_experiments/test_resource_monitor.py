import gc
import time
import unittest
import numpy as np
import psutil
from resource_monitor import ResourceMonitor


class ResourceMonitorTest(unittest.TestCase):
    def test_captures_memory_released_before_inference(self):
        before=psutil.Process().memory_info().rss
        monitor=ResourceMonitor(interval=.02).start()
        bank=np.ones(10_000_000,dtype=np.float64)
        time.sleep(.15)
        del bank
        gc.collect()
        time.sleep(.05)
        monitor.finish()
        self.assertGreater(monitor.peak_rss-before,40*1024**2)


if __name__=='__main__':unittest.main()
