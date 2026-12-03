# Báo cáo Day 18

Mã số: 2A202604058
Link fork GitHub: https://github.com/CybevisKeishaa/K5-L2-DAY18-TranNguyenPhiLong-2A202604058-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (GPU NVIDIA GeForce RTX 3050 Laptop, 4 GB VRAM) cho hai baseline và exp01–exp08; Kaggle (GPU NVIDIA Tesla T4) cho exp09–exp12

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi rà từng ảnh trong cả hai tập ảnh thật theo đúng quy tắc lớp (`car` gồm ô tô con, SUV, bán tải, van, xe tải; `person` chỉ gồm người đi bộ/đứng; loại xe buýt, người đi xe đạp/xe máy, nắp ca-pô xe gắn camera và vật nhỏ hơn 12×12 px), lệnh `python scripts/lab.py labels` cho kết quả:

- **Tập `test_real` (24 ảnh):** tổng cộng **104 `car`, 26 `person`** — so với nhãn YOLO26x gán sẵn: **giữ nguyên 112, chỉnh 9, thêm 9, xóa 22**.
- **Tập `real_train` (30 ảnh):** tổng cộng **141 `car`, 15 `person`** — so với nhãn YOLO26x gán sẵn: **giữ nguyên 145, chỉnh 1, thêm 10, xóa 31**.

**Các nhóm lỗi lặp lại của nhãn gán sẵn (YOLO26x):**
1. **Nhận nhầm nắp ca-pô xe gắn camera thành `car`:** xuất hiện hàng loạt ở vùng đáy ảnh `y = 268–300` trên các khung có ánh nắng chiếu vào ca-pô như `r019.jpg`, `r030.jpg`, `r045.jpg`, `r047.jpg`, `r050.jpg`, `r054.jpg`, `r058.jpg`, `r061.jpg`, `r066.jpg`, `r068.jpg`. Đây là nguyên nhân chính khiến số box bị xóa ở `real_train` lên tới 31 box.
2. **Gán người đang đi xe đạp thành `person`:** YOLO26x gán nhãn `person` cho người đạp xe trên làn đường ở `r011.jpg` (2 người đi xe đạp bên phải), `r012.jpg`, `r018.jpg`, `r025.jpg`, `r029.jpg`, `r031.jpg`, `r033.jpg` và `r034.jpg`. Toàn bộ đều bị xóa đúng quy tắc.
3. **Box giả trên vật thể nền và box trùng chồng lên nhau:** biển hiệu xanh chữ `"SHORELINE"` ở `r031.jpg` bị gán thành `car`; bụi hoa/cọc trắng ở `r014.jpg` bị gán thành `person`; nhiều xe bị gán trùng hai box lồng nhau như `r027.jpg`, `r028.jpg`, `r029.jpg`, `r032.jpg`, `r058.jpg`, `r075.jpg`.
4. **Cắt mất phần đầu hoặc bỏ sót người đi bộ do ô làm mờ che mặt (privacy blur):** trên `r024.jpg`, `r025.jpg`, `r026.jpg` và `r058.jpg`, khuôn mặt người đi bộ được phủ ô vuông xám/nâu nên YOLO26x chỉ vẽ box từ vai trở xuống (cần chỉnh kéo cạnh trên lên sát đỉnh đầu) hoặc bỏ sót hoàn toàn (bỏ sót 3 người đi bộ bên vỉa hè phải ở `r058.jpg`, 2 người ở `r015.jpg`, 1 người ở `r011.jpg`, `r032.jpg`, `r069.jpg`). Ngoài ra model còn bỏ sót xe bị che một phần hoặc ở xa như xe tải trắng sau bụi cây ở `r053.jpg`, xe sau cọc tiêu ở `r056.jpg`, SUV trắng ở `r016.jpg` và xe đậu xa ở `r031.jpg`, `r034.jpg`.

**Trường hợp khó quyết định:**
- Ở `r021.jpg`, vùng bóng râm tối bên vỉa hè phải (`x ≈ 382–394, y ≈ 143–185`) nhìn thoạt qua rất giống một người đi bộ mặc đồ tối đang đứng sát cột đèn. Khi phóng to 4× và tăng sáng mới thấy rõ khung xe đạp màu vàng và hai bánh xe phía dưới — tức là người đang đi xe đạp nên quyết định **không gán `person`**.
- Ở `r030.jpg`, box `car` tại `(341, 150, 351, 169)` bị thân cây che gần kín nửa trái nên thoạt nhìn dễ nhầm với biển báo; khi phóng to thấy rõ kính chắn gió và nắp ca-pô của xe trắng đậu trong lối ra vào phía sau gốc cây nên giữ lại box sát phần nhìn thấy.

Ngoài ra, phân bố sau khi rà cho thấy tập `real_train` lệch lớp rất nặng (**141 `car` nhưng chỉ có 15 `person`**, chiều cao trung bình của `person` chỉ `30.7 px`), là nguyên nhân trực tiếp khiến mô hình chỉ học trên ảnh thật rất yếu ở lớp `person`.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 68.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 50.6 | 63.4 | 37.9 | 81.2 |
| synth_only | 28.5 | 44.3 | 12.8 | 97.0 |

Hai baseline bộc lộ rõ điểm yếu đối lập nhau. `real_only` đạt **50.6 AP50** trên ảnh thật nhưng bị sụt mạnh ở lớp `person` (**37.9**) vì `real_train` chỉ có 15 người đi bộ cỡ nhỏ — nhìn `results/real_only_misses.jpg`, mô hình bỏ sót cả hai người đi bộ rất lớn băng qua đường ngay trước đầu xe ở `r024.jpg` và 4/5 người đứng dưới bóng râm bên trái ở `r015.jpg`. Ngược lại, `synth_only` đạt tới **97.0 AP50** trên `test_synth` nhưng rơi tự do xuống **28.5 AP50** trên `test_real` (`car` 44.3, `person` chỉ còn 12.8, Recall 26.9%), tạo ra **domain gap 68.5 điểm AP50**.

Quan sát `results/synth_only_misses.jpg` cho thấy lỗi bỏ sót rất điển hình:
- Trong `r028.jpg` và `r015.jpg`, `synth_only` bỏ sót toàn bộ nhóm người đi bộ dưới bóng râm vỉa hè trái (`r015.jpg`, 5 người) và bỏ sót cả dãy xe đậu sát nhau cùng chiếc SUV trắng cỡ lớn ngay bên phải (`r028.jpg`).
- Trong `r011.jpg`, mô hình bỏ sót chiếc xe tải thùng Penske (`car`), các xe ở xa và toàn bộ người đi bộ trên vỉa hè. Trong `r026.jpg`, mô hình chỉ bắt được đúng người đi bộ lớn nhất ở sát lề phải (cao ~88 px, gần kích thước người trong CARLA) và bỏ sót 4 người nhỏ hơn hoặc bị làm mờ mặt.

**Các khác biệt cốt lõi giữa ảnh thật và ảnh mô phỏng CARLA gây ra domain gap 68.5 điểm:**
1. **Điều kiện ánh sáng và thời tiết:** 224/448 ảnh `synth` (50%) là cảnh ban đêm có mưa hoặc sương mù (độ sáng trung bình chỉ `59.4/255`), trong khi 100% ảnh `real_train` (`98.6/255`) và `test_real` (`97.7/255`) là đường phố California ban ngày trời khô ráo, nắng gắt xen kẽ bóng râm sâu.
2. **Tỉ lệ kích thước và mật độ vật thể:** Người đi bộ trong `test_synth` có chiều cao trung bình tới `73.7 px` (thường đứng giữa lòng đường sáng rõ), trong khi `test_real` chỉ `47.7 px` và nhiều người đứng trong vùng bóng tối vỉa hè (`r015.jpg`, `r028.jpg`, `r032.jpg`). Mật độ xe cũng chênh mạnh: `test_real` có 104 xe trên 24 ảnh (4.3 xe/ảnh, che khuất nhiều), còn `synth` có tới 217/448 ảnh không có chiếc xe nào (`n_car = 0`).
3. **Chất liệu đồ họa và nhiễu đặc trưng:** Ảnh CARLA có bề mặt phẳng, độ tương phản thấp ở cảnh nhiều mây và nhiều khung chứa xe buýt trắng CARLA chắn ngang (`m060.jpg`, `val-s-03-0005.jpg`); ngược lại ảnh thật có nhiễu cảm biến, phản chiếu kính lái, ngược sáng và ô vuông làm mờ che mặt người đi bộ.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Quá trình thử nghiệm đi theo nguyên tắc thay đổi có kiểm soát, kiểm ảnh sau mỗi lượt (`*_batch.jpg`, `*_augmented.jpg`, `*_misses.jpg`) rồi mới chốt bước tiếp theo:

1. **`exp01_mix200` (Trộn thô 30 thật + 200 synth chưa lọc, không aug):**
   - *Giả thuyết:* Thêm 200 ảnh CARLA vào 30 ảnh thật sẽ bổ sung mẫu `person` và tăng AP50 so với `real_only`.
   - *Kết quả:* AP50 thật **giảm còn 47.9** (`-2.7` so với `real_only`). Dù `car` tăng lên **70.3** (`+6.9`), `person` tụt mạnh xuống **25.5** (`-12.4`, Recall `person` chỉ còn 15.4%).
   - *Phân tích & quyết định:* Ảnh thật chỉ chiếm `30/230 = 13%` tập train và một nửa số ảnh synth là ban đêm/sương mù, khiến mô hình bị kéo lệch về miền CARLA. Quyết định lọc bỏ ảnh ban đêm (`night: 0`), loại 9 ảnh CARLA lỗi nhãn nắp xe/vệt mỏng (`experiments/synth_exclude.txt`: `m021`, `m045`, `m085`, `m092`, `mix-s-04-0023`, `train-s-01-0013`, `train-s-03-0011`, `train-s-03-0054`, `val-s-01-0001`), giảm `synth.count` xuống `100` và lặp ảnh thật `real: 3` (90 thật vs 100 synth).

2. **`exp02_mix100_day` (90 thật + 100 synth ban ngày đã lọc cơ bản, không aug):**
   - *Giả thuyết:* Cân bằng tỉ lệ thật/synth gần 1:1 và bỏ cảnh đêm giúp giữ đặc trưng ảnh thật đồng thời tận dụng thêm mẫu người ban ngày từ CARLA.
   - *Kết quả:* AP50 thật tăng vọt lên **56.4** (`+5.8` so với `real_only`, `+8.5` so với `exp01`), cả hai lớp đều tăng (`car` **67.7**, `person` **45.0**, Recall **59.2%**, Precision **74.8%**).
   - *Soát ảnh `results/exp02_mix100_day_batch.jpg`:* Các box khớp vật thể tốt, nhưng phát hiện một điểm cực kỳ quan trọng: rất nhiều ảnh `n_car = 0` như `m060.jpg`, `m063.jpg`, `m094.jpg` thực chất là cảnh **xe buýt trắng CARLA chắn ngang khung hình** với người đi bộ đứng lẫn vào bánh xe buýt. Trước khi lọc sâu hơn, giữ nguyên tập dữ liệu này để đo riêng tác động của augmentation đơn giản ở lượt 3.

3. **`exp03_simple_aug` (Augmentation đơn giản riêng: `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`, `translate=0.1`, `scale=0.5`):**
   - *Giả thuyết:* Lật ngang, nhiễu màu HSV và thu phóng `scale/translate` sẽ thu hẹp khoảng cách ánh sáng và kích thước mà chưa dùng ghép ảnh nâng cao.
   - *Kết quả:* AP50 thật đạt **56.2** — trong đó `car` nhảy mạnh lên **74.0** (`+6.3` so với `exp02`, `+10.6` so với `real_only`), nhưng `person` giảm xuống **38.5** (`tp=13` tăng 1 nhưng `fp` tăng `10 → 12`).
   - *Soát ảnh `results/exp03_simple_aug_batch.jpg`:* Các phép lật, đổi màu và thu nhỏ giữ box chính xác sát vật thể (`r061.jpg`, `r052.jpg`), nhưng các khung xe buýt CARLA (`m060.jpg`, `m094.jpg`) khi bị thu nhỏ vẫn làm nhiễu đặc trưng `person`. Quyết định thử augmentation nâng cao online (`mosaic`, `mixup`) kèm tăng số bước huấn luyện.

4. **`exp04_adv_mosaic` (Thêm nâng cao online `mosaic=0.8`, `mixup=0.15`, tăng `iterations=800`):**
   - *Giả thuyết:* Ghép 4 ảnh bằng `mosaic` sẽ thu nhỏ người CARLA về cỡ trung bình/nhỏ và pha trộn bối cảnh thật–mô phỏng trong cùng khung hình.
   - *Kết quả:* AP50 thật đạt **55.5** (`car` **72.1**, `person` **39.0**), nhưng **Recall chung tăng mạnh lên 64.6%** (`tp person` tăng lên `14/26`, `tp car` lên `70/104`). Nhìn `results/exp04_adv_mosaic_misses.jpg`, hai người đi bộ lớn ở `r024.jpg` đã được phát hiện đúng (không còn nằm trong top 6 ảnh bỏ sót).
   - *Soát ảnh `results/exp04_adv_mosaic_batch.jpg`:* Thấy rõ một số ô `mosaic` ghép lặp lại ảnh xe buýt CARLA (`m060.jpg`, `m063.jpg`, `m094.jpg`). Do đó, em rà toàn bộ 116 ảnh ban ngày có `min_car=1` và tạo danh sách loại mới `experiments/synth_exclude_clean.txt` (loại tổng cộng 23 ảnh gồm toàn bộ ảnh xe buýt CARLA và nắp xe), thu được **97 ảnh synthetic ban ngày sạch** có đủ cả xe lẫn người.

5. **`exp05_clean_paste` (120 thật + 80 synth sạch + offline copy-paste lên ảnh thật `copies=2`, `paste_car=2`, `paste_person=3`, `blur=0.4`, `jpeg=25`):**
   - *Giả thuyết:* Dán thêm người và xe cắt sẵn theo phối cảnh đường lên 30 ảnh nền đường thật sẽ tăng mạnh số lượng người cỡ nhỏ–vừa ngay trên nền California.
   - *Kết quả:* `car` tiếp tục tăng lên **74.5** (Precision `car` đạt 84.0%), nhưng `person` giảm mạnh xuống **30.0** khiến AP50 chung còn **52.2**.
   - *Soát ảnh `results/exp05_clean_paste_augmented.jpg`:* Các xe dán hòa nhập tương đối ổn nhưng người dán từ CARLA có tông màu cam/sáng và viền mờ alpha nổi bật bất thường trên nền bóng râm thật, dẫn đến mô hình học nhầm dấu hiệu giả và tăng gấp đôi báo động giả `person` (`fp` tăng vọt lên 21). Quyết định **không dán `paste_person` nữa**.

6. **`exp06_clean_style_fda` (120 thật + 80 synth sạch + offline `style="fda"`, `copies=1` lên ảnh synth):**
   - *Giả thuyết:* Thay biên độ tần số thấp của CARLA bằng ảnh `real_train` qua FDA giúp đồng bộ tông sáng giữa hai miền.
   - *Kết quả:* AP50 thật đạt **53.2** (`car` **72.1**, `person` **34.4**, Recall **66.2%** — cao nhất các lượt 480 px).
   - *Soát ảnh `results/exp06_clean_style_fda_augmented.jpg`:* Phát hiện lỗi thị giác rõ rệt: FDA (`beta=0.01`) tạo ra **các quầng màu cầu vồng xanh/tím/vàng loang lổ trên mặt đường và bầu trời**, làm méo đặc trưng màu của người đi bộ và xe. Quyết định bỏ FDA, đồng thời nâng cấp hai nút thắt kiến trúc cho vật thể nhỏ là `imgsz=640` và mở khóa backbone `freeze=0`.

7. **`exp07_imgsz640_unfreeze` (120 thật + 80 synth sạch, `imgsz=640`, `freeze=0`, `iterations=1200`, online aug sạch không offline):**
   - *Giả thuyết:* Tăng độ phân giải đầu vào từ 480 lên 640 (tăng 1.78× diện tích đặc trưng cho người 8×24 px và xe xa) kết hợp mở khóa toàn bộ backbone (`freeze=0`) và tăng `iterations=1200` sẽ giúp mạng học trực tiếp đặc trưng đường phố độ phân giải cao.
   - *Kết quả:* AP50 thật bật tăng lên **59.1** (`+8.5` so với `real_only`, `car` **73.4**, `person` **44.8**, Precision **79.6%**).
   - *Quyết định:* Xác nhận `imgsz=640` + `freeze=0` + tập 80 ảnh synth ban ngày sạch là bước nhảy lớn. Bước tiếp theo thay FDA bằng **histogram matching (`style="hist"`)** vốn không tạo quầng nhiễu tần số.

8. **`exp08_imgsz640_hist` (Giữ nguyên `exp07`, chỉ thêm offline `style="hist"`, `copies=1`, `apply_to="synth"`):**
   - *Giả thuyết:* Cân khớp phân bố màu từng kênh RGB (`hist`) từ `real_train` sang 80 ảnh synth sạch sẽ biến ánh sáng phẳng màu xám của CARLA thành tương phản nắng/bóng râm kiểu ảnh thật mà không sinh quầng màu cầu vồng như FDA.
   - *Kết quả:* AP50 thật nhảy vọt thêm `+4.5` điểm lên **63.6** — cao nhất toàn bộ quá trình (`car` **75.7**, `person` **51.5**, Recall **63.8%**, Precision **76.9%**).
   - *Soát ảnh `results/exp08_imgsz640_hist_augmented.jpg` và `results/exp08_imgsz640_hist_batch.jpg`:* Ảnh CARLA sau `hist` có bầu trời xanh sáng, mặt đường nhựa tương phản đậm và bóng râm sâu rất gần với ảnh đường phố California thật, không hề có quầng nhiễu màu, toàn bộ box giữ nguyên chính xác. Nhìn `results/exp08_imgsz640_hist_misses.jpg`, phần còn sót chủ yếu là người rất nhỏ (<10 px bề ngang) trong bóng tối sâu (`r015.jpg`, `r032.jpg`) và xe khuất phía sau xe khác (`r028.jpg`).

9. **`exp09_hist2x_640` (Chạy trên Kaggle T4 — mở rộng lên toàn bộ 97 ảnh synth sạch, `copies=2` `style="hist"`, `real=6`, `mosaic=0.75`, `mixup=0.1`, `scale=0.5`, `iterations=1600`, `freeze=0`):**
   - *Giả thuyết:* Nhân đôi số bản `hist` (`copies=2`, 194 bản chuyển màu) và kéo dài huấn luyện lên 1600 bước sẽ cải thiện thêm `person` và `car`.
   - *Kết quả:* `car` đạt kỷ lục **77.3 AP50** (`+13.9` so với `real_only`, Recall `car` 72.1%), nhưng `person` tụt về **40.0** khiến AP50 chung còn **58.6**.
   - *Phân tích & quyết định:* Dùng `copies=2` làm tổng ảnh mô phỏng (`97 + 194 = 291`) lấn át ảnh thật (`180`) kết hợp `1600` bước và `freeze=0` khiến lớp `person` bắt đầu overfit về ngoại hình người CARLA. Quyết định kiểm chứng trực tiếp bằng 3 lượt ablation song song trên Kaggle T4 (`exp10`–`exp12`).

10. **`exp10_hist2x_freeze5` (Ablation từ `exp09`: chỉ đổi `freeze=5` thay vì `freeze=0`):**
    - *Giả thuyết:* Giữ cố định 5 tầng trích xuất cạnh/kết cấu đầu tiên từ COCO sẽ kìm hãm overfit vào đồ họa CARLA khi train dài 1600 bước.
    - *Kết quả:* Giữ nguyên kỷ lục `car` **77.3 AP50** và kéo `person` tăng từ `40.0` lên **42.9** (AP50 chung tăng lên **60.1**, `+1.5` so với `exp09`), xác nhận `freeze=5` tổng quát hóa tốt hơn `freeze=0` khi số bước dài và tỉ lệ synth cao.

11. **`exp11_hist_real8_nomixup` (Tăng ảnh thật `real=8` = 240 ảnh, giảm `copies=1` = 97 bản `hist`, tắt `mixup`, giữ `mosaic=0.6`, `iterations=1600`):**
    - *Giả thuyết:* Đưa tỉ trọng ảnh thật lên `55%` và tắt `mixup` (tránh làm mờ bóng người cỡ nhỏ) sẽ tăng độ chính xác trên ảnh thật.
    - *Kết quả:* Precision tăng mạnh lên **81.7%** và Recall đạt **65.4%**, nhưng AP50 chung đạt **58.7** (`car` 75.4, `person` 42.0) — cho thấy kéo dài lên `1600` bước với `real=8` lặp lại 30 ảnh thật nhiều lần vẫn làm giảm nhẹ độ tổng quát hóa ở lớp `person` so với điểm dừng `1200` bước của `exp08`.

12. **`exp12_hist_dayclear_640` (Lọc chặt nhất: chỉ 47 ảnh synth ban ngày trời quang không mưa `night=0`, `rain=0`, `fog=0`, `min_car=1`, `copies=2` `style="hist"`, `real=6`, `mosaic=0.6`, `iterations=1600`):**
    - *Giả thuyết:* Loại hoàn toàn cả ảnh ban ngày có mưa/mây xám (`rain=1`) để chỉ giữ các khung nắng gắt `Town10HD`/`Town03` sát miền California nhất sẽ giảm báo động giả mạnh.
    - *Kết quả:* AP50 thật đạt **61.8** (cao thứ nhì toàn bộ 12 thử nghiệm), `car` **75.8**, `person` **47.9**, đặc biệt **Precision vọt lên kỷ lục 87.2%** (`car` Precision 90.9%, `person` Precision 70.6%, tổng FP giảm sâu xuống chỉ còn 12).
    - *Soát ảnh `results/exp12_hist_dayclear_640_augmented.jpg` và `results/exp12_hist_dayclear_640_misses.jpg`:* Các khung trời quang sau `hist` tái tạo ánh nắng và bóng đổ rất sắc nét; tuy nhiên việc chỉ giữ 47 ảnh synth gốc làm giảm độ đa dạng tư thế/bối cảnh người đi bộ so với 80 ảnh của `exp08` nên `person` AP50 dừng ở `47.9` (kém `exp08` 3.6 điểm).

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 50.6 | 63.4 | 37.9 | 53.8 | 69.3 | 81.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 28.5 | 44.3 | 12.8 | 26.9 | 79.5 | 97.0 |
| exp08_imgsz640_hist | 120+80+80 | 1200 | 640 | 0 | 63.6 | 75.7 | 51.5 | 63.8 | 76.9 | 97.1 |
| exp12_hist_dayclear_640 | 180+47+94 | 1600 | 640 | 0 | 61.8 | 75.8 | 47.9 | 63.1 | 87.2 | 96.8 |
| exp10_hist2x_freeze5 | 180+97+194 | 1600 | 640 | 5 | 60.1 | 77.3 | 42.9 | 63.1 | 77.4 | 99.1 |
| exp07_imgsz640_unfreeze | 120+80+0 | 1200 | 640 | 0 | 59.1 | 73.4 | 44.8 | 60.0 | 79.6 | 97.8 |
| exp11_hist_real8_nomixup | 240+97+97 | 1600 | 640 | 0 | 58.7 | 75.4 | 42.0 | 65.4 | 81.7 | 98.7 |
| exp09_hist2x_640 | 180+97+194 | 1600 | 640 | 0 | 58.6 | 77.3 | 40.0 | 64.6 | 77.1 | 97.2 |
| exp02_mix100_day | 90+100+0 | 400 | 480 | 10 | 56.4 | 67.7 | 45.0 | 59.2 | 74.8 | 100.0 |
| exp03_simple_aug | 90+100+0 | 400 | 480 | 10 | 56.2 | 74.0 | 38.5 | 60.0 | 72.2 | 100.0 |
| exp04_adv_mosaic | 90+100+0 | 800 | 480 | 10 | 55.5 | 72.1 | 39.0 | 64.6 | 73.7 | 100.0 |
| exp06_clean_style_fda | 120+80+80 | 800 | 480 | 10 | 53.2 | 72.1 | 34.4 | 66.2 | 71.1 | 99.8 |
| exp05_clean_paste | 120+80+60 | 800 | 480 | 10 | 52.2 | 74.5 | 30.0 | 60.8 | 69.9 | 99.5 |
| exp01_mix200 | 30+200+0 | 400 | 480 | 10 | 47.9 | 70.3 | 25.5 | 53.1 | 76.7 | 100.0 |

**Cấu hình đã chọn:** **`exp08_imgsz640_hist`** (`experiments/exp08_imgsz640_hist.json`), kết hợp 120 lượt ảnh thật (`real=4`), 80 ảnh synthetic ban ngày sạch có cả xe và người (`night=0`, `min_car=1`, loại 23 ảnh lỗi/xe buýt bằng `experiments/synth_exclude_clean.txt`), 80 bản chuyển phong cách màu bằng histogram matching (`offline.style="hist"`, `copies=1`, `apply_to="synth"`), augmentation online (`fliplr=0.5`, `hsv`, `translate=0.1`, `scale=0.4`, `mosaic=0.6`), độ phân giải `imgsz=640`, mở khóa toàn bộ backbone `freeze=0` và `iterations=1200`.

**Mức cải thiện so với baseline:** `exp08_imgsz640_hist` đạt **63.6 AP50** trên `test_real`, **tăng +13.0 điểm AP50 so với `real_only` (50.6)** và **tăng +35.1 điểm AP50 so với `synth_only` (28.5)**. Sự cải thiện diễn ra đồng đều ở cả hai lớp và mọi chỉ số: `car` tăng từ `63.4` lên **75.7** (`+12.3`), `person` tăng từ `37.9` lên **51.5** (`+13.6`), Recall tăng `+10.0` điểm phần trăm (`53.8% → 63.8%`) và Precision tăng `+7.6` điểm phần trăm (`69.3% → 76.9%`). Bốn bài học cốt lõi rút ra từ 12 lượt thực nghiệm là: (1) lọc đúng miền ảnh synthetic (bỏ ban đêm và loại khung xe buýt CARLA) kết hợp cân bằng tỉ lệ ảnh thật quyết định việc trộn dữ liệu có lợi hay có hại; (2) soi ảnh sau biến đổi giúp phát hiện sớm lỗi thị giác làm tụt AP50 như quầng cầu vồng của FDA và viền mờ của copy-paste người; (3) nâng `imgsz=640` + `style="hist"` giải quyết đồng thời khoảng cách kích thước vật nhỏ và khoảng cách phân bố màu/tương phản; (4) kéo dài lên `1600` bước hoặc lặp `copies=2` (`exp09`–`exp12`) tăng mạnh `car` (`77.3`) và Precision (`87.2%` ở `exp12`) nhưng lại làm suy giảm nhẹ lớp `person` so với điểm cân bằng ở `1200` bước của `exp08`.

**Giới hạn của bằng chứng:**
1. **Thiên lệch chọn cấu hình trên cùng 24 ảnh `test_real`:** Toàn bộ 12 thử nghiệm đều được so sánh và chọn lọc trên cùng một tập 24 ảnh thật (chỉ có 26 nhãn `person` và 104 nhãn `car`). Với mẫu nhỏ như vậy, chỉ cần thay đổi 1–2 dự đoán đúng/sai ở lớp `person` đã có thể làm AP50 `person` dao động 3–5 điểm; do đó mức tăng `+13.0` AP50 trên `test_real` có thể hơi lạc quan khi chuyển sang tập chấm riêng chưa từng thấy.
2. **Chưa đo phương sai đa seed:** Các lượt so sánh chính đều chạy cố định ở `seed=0`; đổi seed sẽ thay đổi tập con ảnh synthetic được rút mẫu, ảnh tham chiếu dùng cho histogram matching và thứ tự mini-batch.
3. **Phạm vi miền dữ liệu và nguy cơ overfit khi `freeze=0`:** Do cả `real_train` và `test_real` đều là ảnh ban ngày trời khô ở California nên cấu hình tối ưu hiện tại thiên về điều kiện ban ngày (đã lọc `night=0`) và chưa kiểm chứng được khả năng tổng quát hóa trên ảnh đường ban đêm, mưa hoặc góc camera khác. Ngoài ra, việc mở khóa toàn bộ backbone (`freeze=0`) trên 30 ảnh thật gốc vẫn tiềm ẩn rủi ro khớp hơi sát đặc trưng màu sắc/góc quay của tập `real_train`, và mô hình vẫn còn xu hướng nhận nhầm người đi xe đạp thành `person` do kế thừa tiền huấn luyện COCO trong khi `real_train` không có mẫu âm người đi xe đạp.
