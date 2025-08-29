import psutil
import torch
import time
from datetime import datetime
import threading
import json

#pip install psutil pynvml

class ResourceTracker:
    def __init__(self, log_interval=10):
        """
        Resource tracker for memory and time monitoring
        log_interval: seconds between measurements
        """
        self.log_interval = log_interval
        self.is_tracking = False
        self.tracking_thread = None
        self.start_time = None
        
        self.timestamps = []
        self.cpu_usage = []
        self.ram_usage_mb = []
        self.ram_usage_percent = []
        self.gpu_memory_used_mb = []
        self.gpu_memory_total_mb = []
        self.gpu_utilization = []

        self.epoch_times = []
        self.epoch_memory_peak = []
        self.epoch_gpu_peak = []
        
    def _track_resources(self):
        while self.is_tracking:
            timestamp = time.time() - self.start_time
            self.timestamps.append(timestamp)
            
            cpu_percent = psutil.cpu_percent(interval=1)
            ram = psutil.virtual_memory()
            
            self.cpu_usage.append(cpu_percent)
            self.ram_usage_mb.append(ram.used / (1024**2))  # MB
            self.ram_usage_percent.append(ram.percent)
            
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.memory_stats()
                allocated_mb = gpu_memory.get('allocated_bytes.all.current', 0) / (1024**2)
                reserved_mb = gpu_memory.get('reserved_bytes.all.current', 0) / (1024**2)
                
                self.gpu_memory_used_mb.append(allocated_mb)
                self.gpu_memory_total_mb.append(reserved_mb)
                
                try:
                    import pynvml
                    if not hasattr(self, 'nvml_initialized'):
                        pynvml.nvmlInit()
                        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                        self.nvml_initialized = True
                    
                    util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
                    self.gpu_utilization.append(util.gpu)
                except:
                    self.gpu_utilization.append(0)
            else:
                self.gpu_memory_used_mb.append(0)
                self.gpu_memory_total_mb.append(0)
                self.gpu_utilization.append(0)
                
            time.sleep(self.log_interval)
    
    def start_tracking(self):
        if not self.is_tracking:
            self.start_time = time.time()
            self.is_tracking = True
            self.tracking_thread = threading.Thread(target=self._track_resources)
            self.tracking_thread.daemon = True
            self.tracking_thread.start()
            print(f"🔍 Resource tracking started at {datetime.now().strftime('%H:%M:%S')}")
    
    def stop_tracking(self):
        if self.is_tracking:
            self.is_tracking = False
            if self.tracking_thread:
                self.tracking_thread.join()
            print(f"⏹️ Resource tracking stopped at {datetime.now().strftime('%H:%M:%S')}")
    
    def log_epoch_stats(self, epoch, epoch_start_time, app_logger):
        epoch_duration = time.time() - epoch_start_time
        self.epoch_times.append(epoch_duration)
        
        current_ram_peak = max(self.ram_usage_mb[-10:]) if len(self.ram_usage_mb) > 0 else 0
        current_gpu_peak = max(self.gpu_memory_used_mb[-10:]) if len(self.gpu_memory_used_mb) > 0 else 0
        
        self.epoch_memory_peak.append(current_ram_peak)
        self.epoch_gpu_peak.append(current_gpu_peak)
        
        current_ram = psutil.virtual_memory().used / (1024**2)
        current_gpu = 0
        if torch.cuda.is_available():
            current_gpu = torch.cuda.memory_allocated() / (1024**2)
        
        stats_msg = (
            f"Epoch {epoch+1} Resource Stats:\n"
            f"  ⏱️  Duration: {epoch_duration:.2f}s\n"
            f"  🧠 RAM Usage: {current_ram:.1f}MB (Peak: {current_ram_peak:.1f}MB)\n"
            f"  🎮 GPU Memory: {current_gpu:.1f}MB (Peak: {current_gpu_peak:.1f}MB)\n"
            f"  💾 Total Training Time: {(time.time() - self.start_time)/60:.1f} minutes"
        )
        
        app_logger.info(stats_msg)
        
        print(f"\n📊 {stats_msg}")
        print("="*60)
        
    def get_summary_stats(self):
        if not self.timestamps:
            return {}
            
        total_time = max(self.timestamps) if self.timestamps else 0
        
        summary = {
            'total_training_time_minutes': total_time / 60,
            'total_training_time_hours': total_time / 3600,
            'average_epoch_time_seconds': sum(self.epoch_times) / len(self.epoch_times) if self.epoch_times else 0,
            'peak_ram_usage_mb': max(self.ram_usage_mb) if self.ram_usage_mb else 0,
            'peak_gpu_memory_mb': max(self.gpu_memory_used_mb) if self.gpu_memory_used_mb else 0,
            'average_cpu_usage_percent': sum(self.cpu_usage) / len(self.cpu_usage) if self.cpu_usage else 0,
            'average_gpu_utilization_percent': sum(self.gpu_utilization) / len(self.gpu_utilization) if self.gpu_utilization else 0,
            'epoch_times': self.epoch_times,
            'epoch_memory_peaks': self.epoch_memory_peak,
            'epoch_gpu_peaks': self.epoch_gpu_peak
        }
        
        return summary
    
    def get_detailed_logs(self):
        return {
            'timestamps': self.timestamps,
            'cpu_usage': self.cpu_usage,
            'ram_usage_mb': self.ram_usage_mb,
            'ram_usage_percent': self.ram_usage_percent,
            'gpu_memory_used_mb': self.gpu_memory_used_mb,
            'gpu_memory_total_mb': self.gpu_memory_total_mb,
            'gpu_utilization': self.gpu_utilization,
            'epoch_times': self.epoch_times,
            'epoch_memory_peak': self.epoch_memory_peak,
            'epoch_gpu_peak': self.epoch_gpu_peak
        }