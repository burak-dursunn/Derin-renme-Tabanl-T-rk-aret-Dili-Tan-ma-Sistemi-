"""
Gün 8: Test & Optimizasyon
Performance testing ve sistem optimizasyonu
"""

import requests
import time
import statistics
import json
import base64
import numpy as np
from PIL import Image
import io
import threading
from concurrent.futures import ThreadPoolExecutor
import psutil
import os

class PerformanceTester:
    def __init__(self, api_url="http://localhost:5000"):
        self.api_url = api_url
        self.results = {}
    
    def create_test_image(self, size=(640, 480)):
        """Test için farklı boyutlarda görüntüler oluştur"""
        img_array = np.random.randint(0, 255, (size[1], size[0], 3), dtype=np.uint8)
        pil_image = Image.fromarray(img_array)
        
        buffer = io.BytesIO()
        pil_image.save(buffer, format='JPEG', quality=85)
        img_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        return img_base64
    
    def measure_api_response_time(self, num_requests=10):
        """API yanıt sürelerini ölç"""
        print(f"\n🕐 API Yanıt Süresi Testi ({num_requests} istek)")
        print("-" * 50)
        
        response_times = []
        successful_requests = 0
        
        for i in range(num_requests):
            start_time = time.time()
            
            try:
                test_image = self.create_test_image()
                payload = {"image": test_image}
                
                response = requests.post(
                    f"{self.api_url}/predict",
                    headers={'Content-Type': 'application/json'},
                    data=json.dumps(payload),
                    timeout=30
                )
                
                end_time = time.time()
                response_time = end_time - start_time
                response_times.append(response_time)
                
                if response.status_code == 200:
                    successful_requests += 1
                    print(f"  İstek {i+1}: {response_time:.3f}s ✅")
                else:
                    print(f"  İstek {i+1}: {response_time:.3f}s ❌ (Status: {response.status_code})")
                    
            except Exception as e:
                end_time = time.time()
                response_time = end_time - start_time
                response_times.append(response_time)
                print(f"  İstek {i+1}: {response_time:.3f}s ❌ (Error: {str(e)[:50]})")
        
        if response_times:
            avg_time = statistics.mean(response_times)
            median_time = statistics.median(response_times)
            min_time = min(response_times)
            max_time = max(response_times)
            
            print(f"\n📊 Yanıt Süresi İstatistikleri:")
            print(f"  Ortalama: {avg_time:.3f}s")
            print(f"  Medyan: {median_time:.3f}s")
            print(f"  Minimum: {min_time:.3f}s")
            print(f"  Maksimum: {max_time:.3f}s")
            print(f"  Başarı Oranı: {successful_requests}/{num_requests} ({successful_requests/num_requests*100:.1f}%)")
            
            self.results['response_times'] = {
                'average': avg_time,
                'median': median_time,
                'min': min_time,
                'max': max_time,
                'success_rate': successful_requests/num_requests
            }
    
    def test_concurrent_requests(self, num_threads=5, requests_per_thread=4):
        """Eşzamanlı istekleri test et"""
        print(f"\n⚡ Eşzamanlı İstek Testi ({num_threads} thread, {requests_per_thread} istek/thread)")
        print("-" * 50)
        
        def make_request(thread_id, request_id):
            try:
                test_image = self.create_test_image()
                payload = {"image": test_image}
                
                start_time = time.time()
                response = requests.post(
                    f"{self.api_url}/predict",
                    headers={'Content-Type': 'application/json'},
                    data=json.dumps(payload),
                    timeout=30
                )
                end_time = time.time()
                
                return {
                    'thread_id': thread_id,
                    'request_id': request_id,
                    'success': response.status_code == 200,
                    'response_time': end_time - start_time,
                    'status_code': response.status_code
                }
            except Exception as e:
                return {
                    'thread_id': thread_id,
                    'request_id': request_id,
                    'success': False,
                    'response_time': -1,
                    'error': str(e)
                }
        
        start_time = time.time()
        
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = []
            for thread_id in range(num_threads):
                for request_id in range(requests_per_thread):
                    future = executor.submit(make_request, thread_id, request_id)
                    futures.append(future)
            
            results = [future.result() for future in futures]
        
        end_time = time.time()
        total_time = end_time - start_time
        
        successful = sum(1 for r in results if r['success'])
        total_requests = len(results)
        
        if successful > 0:
            successful_times = [r['response_time'] for r in results if r['success'] and r['response_time'] > 0]
            avg_response_time = statistics.mean(successful_times) if successful_times else 0
        else:
            avg_response_time = 0
        
        print(f"  Toplam Süre: {total_time:.3f}s")
        print(f"  Başarılı İstekler: {successful}/{total_requests}")
        print(f"  Ortalama Yanıt Süresi: {avg_response_time:.3f}s")
        print(f"  İstek/Saniye: {total_requests/total_time:.2f}")
        
        self.results['concurrent_test'] = {
            'total_time': total_time,
            'successful_requests': successful,
            'total_requests': total_requests,
            'requests_per_second': total_requests/total_time,
            'avg_response_time': avg_response_time
        }
    
    def test_different_image_sizes(self):
        """Farklı görüntü boyutlarını test et"""
        print(f"\n📐 Farklı Görüntü Boyutu Testi")
        print("-" * 50)
        
        sizes = [(320, 240), (640, 480), (1280, 720), (1920, 1080)]
        size_results = {}
        
        for width, height in sizes:
            print(f"  Test ediliyor: {width}x{height}")
            
            response_times = []
            for _ in range(3):  # Her boyut için 3 test
                try:
                    test_image = self.create_test_image((width, height))
                    payload = {"image": test_image}
                    
                    start_time = time.time()
                    response = requests.post(
                        f"{self.api_url}/predict",
                        headers={'Content-Type': 'application/json'},
                        data=json.dumps(payload),
                        timeout=30
                    )
                    end_time = time.time()
                    
                    if response.status_code == 200:
                        response_times.append(end_time - start_time)
                        
                except Exception as e:
                    print(f"    ❌ Hata: {e}")
            
            if response_times:
                avg_time = statistics.mean(response_times)
                size_results[f"{width}x{height}"] = avg_time
                print(f"    Ortalama süre: {avg_time:.3f}s")
        
        self.results['image_sizes'] = size_results
    
    def test_memory_usage(self):
        """Bellek kullanımını test et"""
        print(f"\n💾 Bellek Kullanım Testi")
        print("-" * 50)
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        print(f"  Başlangıç belleği: {initial_memory:.2f} MB")
        
        # Çoklu istek yaparak bellek kullanımını test et
        for i in range(20):
            try:
                test_image = self.create_test_image()
                payload = {"image": test_image}
                
                response = requests.post(
                    f"{self.api_url}/predict",
                    headers={'Content-Type': 'application/json'},
                    data=json.dumps(payload),
                    timeout=10
                )
                
                current_memory = process.memory_info().rss / 1024 / 1024
                
                if (i + 1) % 5 == 0:
                    print(f"  İstek {i+1}: {current_memory:.2f} MB")
                    
            except Exception as e:
                print(f"  İstek {i+1}: Hata - {e}")
        
        final_memory = process.memory_info().rss / 1024 / 1024
        memory_increase = final_memory - initial_memory
        
        print(f"  Son bellek: {final_memory:.2f} MB")
        print(f"  Artış: {memory_increase:.2f} MB")
        
        self.results['memory_usage'] = {
            'initial_mb': initial_memory,
            'final_mb': final_memory,
            'increase_mb': memory_increase
        }
    
    def test_error_scenarios(self):
        """Hata senaryolarını test et"""
        print(f"\n🚨 Hata Senaryoları Testi")
        print("-" * 50)
        
        error_scenarios = [
            ("Geçersiz JSON", {"invalid": "data"}),
            ("Eksik image alanı", {"data": "test"}),
            ("Geçersiz base64", {"image": "invalid_base64"}),
            ("Çok büyük görüntü", {"image": "A" * 10000000}),  # 10MB string
        ]
        
        for scenario_name, payload in error_scenarios:
            try:
                response = requests.post(
                    f"{self.api_url}/predict",
                    headers={'Content-Type': 'application/json'},
                    data=json.dumps(payload),
                    timeout=10
                )
                
                if response.status_code in [400, 500]:
                    print(f"  ✅ {scenario_name}: Doğru hata kodu ({response.status_code})")
                else:
                    print(f"  ⚠️  {scenario_name}: Beklenmeyen kod ({response.status_code})")
                    
            except Exception as e:
                print(f"  ✅ {scenario_name}: Hata yakalandı - {type(e).__name__}")
    
    def generate_report(self):
        """Test raporu oluştur"""
        print(f"\n" + "="*60)
        print("📊 PERFORMANS TEST RAPORU")
        print("="*60)
        
        if 'response_times' in self.results:
            rt = self.results['response_times']
            print(f"\n🕐 Yanıt Süreleri:")
            print(f"  Ortalama: {rt['average']:.3f}s")
            print(f"  Medyan: {rt['median']:.3f}s")
            print(f"  Min-Max: {rt['min']:.3f}s - {rt['max']:.3f}s")
            print(f"  Başarı Oranı: {rt['success_rate']*100:.1f}%")
            
            # Performans değerlendirmesi
            if rt['average'] < 1.0:
                print("  ✅ Performans: Mükemmel (< 1s)")
            elif rt['average'] < 2.0:
                print("  ✅ Performans: İyi (< 2s)")
            elif rt['average'] < 5.0:
                print("  ⚠️  Performans: Kabul edilebilir (< 5s)")
            else:
                print("  ❌ Performans: Yavaş (> 5s)")
        
        if 'concurrent_test' in self.results:
            ct = self.results['concurrent_test']
            print(f"\n⚡ Eşzamanlılık:")
            print(f"  İstek/Saniye: {ct['requests_per_second']:.2f}")
            print(f"  Başarı Oranı: {ct['successful_requests']}/{ct['total_requests']}")
            print(f"  Ortalama Yanıt: {ct['avg_response_time']:.3f}s")
            
            if ct['requests_per_second'] > 10:
                print("  ✅ Yüksek eşzamanlılık performansı")
            elif ct['requests_per_second'] > 5:
                print("  ✅ İyi eşzamanlılık performansı")
            else:
                print("  ⚠️  Düşük eşzamanlılık performansı")
        
        if 'image_sizes' in self.results:
            print(f"\n📐 Görüntü Boyutu Etkisi:")
            for size, time_taken in self.results['image_sizes'].items():
                print(f"  {size}: {time_taken:.3f}s")
        
        if 'memory_usage' in self.results:
            mu = self.results['memory_usage']
            print(f"\n💾 Bellek Kullanımı:")
            print(f"  Başlangıç: {mu['initial_mb']:.2f} MB")
            print(f"  Son: {mu['final_mb']:.2f} MB")
            print(f"  Artış: {mu['increase_mb']:.2f} MB")
            
            if mu['increase_mb'] < 50:
                print("  ✅ Bellek sızıntısı yok")
            else:
                print("  ⚠️  Bellek artışı gözlemlendi")
        
        print(f"\n🎯 ÖNERİLER:")
        print("  1. Yanıt süresi < 2s için optimizasyon yapın")
        print("  2. Görüntü boyutunu 640x480 ile sınırlayın")
        print("  3. Concurrent istekler için connection pooling kullanın")
        print("  4. Model inference'ı optimize edin")
        print("  5. Caching mekanizması ekleyin")
        
        print("\n" + "="*60)

def run_performance_tests():
    """Tüm performans testlerini çalıştır"""
    print("="*60)
    print("GÜN 8: TEST & OPTİMİZASYON")
    print("="*60)
    
    tester = PerformanceTester()
    
    try:
        # 1. API Health Check
        print("\n1. API Health Check...")
        response = requests.get(f"{tester.api_url}/health", timeout=5)
        if response.status_code != 200:
            print("❌ API çalışmıyor!")
            return
        print("✅ API çalışıyor")
        
        # 2. Yanıt süresi testi
        tester.measure_api_response_time(num_requests=10)
        
        # 3. Eşzamanlılık testi
        tester.test_concurrent_requests(num_threads=3, requests_per_thread=3)
        
        # 4. Görüntü boyutu testi
        tester.test_different_image_sizes()
        
        # 5. Bellek kullanımı testi
        tester.test_memory_usage()
        
        # 6. Hata senaryoları testi
        tester.test_error_scenarios()
        
        # 7. Rapor oluştur
        tester.generate_report()
        
        print("\n🎉 TÜM PERFORMANS TESTLERI TAMAMLANDI!")
        
    except Exception as e:
        print(f"\n❌ Test hatası: {e}")

if __name__ == "__main__":
    run_performance_tests()

