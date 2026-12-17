# Nöbet (On-Call) Sistemi

Üretim sistemlerinde oluşan sorunlara mesai dışında müdahale için nöbet sistemi uygulanır.

## Nöbet Rotasyonu

Backend ekibindeki her mühendis sırayla bir hafta nöbet tutar. Nöbet haftası pazartesi 10:00'da başlar ve bir sonraki pazartesi 10:00'da biter. Rotasyon PagerDuty üzerinde tutulur.

## Müdahale Süreleri

Kritik (P1) alarmlara 15 dakika içinde, yüksek öncelikli (P2) alarmlara 1 saat içinde yanıt verilmelidir. P3 alarmlar bir sonraki iş gününe bırakılabilir.

## Nöbet Ücreti

Nöbet tutan mühendise hafta başına 4.000 TL nöbet ücreti ödenir. Mesai dışında gerçek bir olaya müdahale edildiyse ertesi gün yarım gün telafi izni kullanılabilir.

## Olay Sonrası Rapor

Her P1 olayından sonra 3 iş günü içinde suçlayıcı olmayan (blameless) bir olay sonrası raporu yazılır ve Confluence'taki Olaylar alanına eklenir.
