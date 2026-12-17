# Deploy Süreci

Üretim ortamına kod çıkışı bu sayfadaki kurallara göre yapılır.

## Ortamlar

Üç ortam vardır: dev, staging ve production. Her birleştirme (merge) otomatik olarak dev ortamına çıkar. Staging'e çıkış her gün 14:00'te otomatik yapılır.

## Production'a Çıkış

Production deploy'ları pazartesiden perşembeye 10:00 ile 16:00 arasında yapılır. Cuma günleri ve resmi tatil öncesi günlerde production deploy yasaktır; acil düzeltmeler için CTO onayı gerekir. Deploy, GitHub Actions üzerindeki "release" iş akışıyla başlatılır.

## Geri Alma (Rollback)

Deploy sonrası hata oranı yüzde 2'yi geçerse sürüm otomatik olarak geri alınır. Elle geri alma için Argo CD üzerinden önceki sürüm seçilir ve #deploy kanalına bilgi verilir.

## Deploy Kontrol Listesi

Deploy öncesi tüm testlerin geçmiş olması, en az bir onaylı kod incelemesi ve değişiklik notunun (changelog) güncellenmiş olması gerekir.
