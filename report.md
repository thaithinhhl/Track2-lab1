Trong bài lab này, em triển khai phương án CPU (t3.micro) thay cho GPU do tài khoản AWS mới bị giới hạn quota và không tạo được instance GPU/r5.2xlarge theo kế hoạch ban đầu.


Kết quả benchmark trên bộ dữ liệu Credit Card Fraud (284,807 dòng) cho thời gian load dữ liệu khoảng 2.62 giây.


Thời gian huấn luyện LightGBM đo được khoảng 6.45 giây, best iteration là 56.


Về chất lượng mô hình, AUC-ROC đạt 0.9812 và accuracy đạt 0.9982, cho thấy khả năng phân biệt gian lận vẫn tốt trên phương án CPU.


Về inference, độ trễ dự đoán 1 dòng khoảng 1.37 ms và throughput đạt khoảng 291,187 dòng/giây (batch 1000 dòng).


So với phương án GPU kỳ vọng, CPU có thể chậm hơn ở các tác vụ huấn luyện lớn hơn, nhưng vẫn đáp ứng tốt yêu cầu bài lab với dữ liệu thực tế.


Lý do chính phải dùng CPU là do hạn chế quota của tài khoản (Free Tier/new account), giúp em vẫn hoàn thành đầy đủ quy trình Terraform -> triển khai cloud -> training -> inference -> kiểm tra billing.
