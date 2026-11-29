#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>

using namespace cv;
using namespace std;

int main() {
    // 1. 读取图像（灰度图模式）
    Mat src = imread("E:/jiqishijue/test/3.jpg", IMREAD_GRAYSCALE);
    if (src.empty()) {
        cout << "无法读取图像，请检查路径！" << endl;
        return -1;
    }

    // 转换为彩色图用于后续画图展示
    Mat displayImg;
    cvtColor(src, displayImg, COLOR_GRAY2BGR);

    // 2. 图像预处理：中值滤波去噪
    Mat blurred;
    medianBlur(src, blurred, 5);

    // 3. 霍夫圆检测
    vector<Vec3f> circles;
    // 参数可依据实际识别效果微调
    HoughCircles(blurred, circles, HOUGH_GRADIENT, 1, 30, 100, 30, 10, 200);

    // 4. 过滤完整圆形、计数并标注序号
    int completeCircleCount = 0;

    for (size_t i = 0; i < circles.size(); i++) {
        Point center(cvRound(circles[i][0]), cvRound(circles[i][1]));
        int radius = cvRound(circles[i][2]);

        // 判断圆形是否完整（圆的最外侧边缘没有超出图像边界）
        bool isComplete = (center.x - radius >= 0) &&
            (center.y - radius >= 0) &&
            (center.x + radius < src.cols) &&
            (center.y + radius < src.rows);

        if (isComplete) {
            completeCircleCount++;

            // 画出完整的圆（红色）和圆心（绿色）
            circle(displayImg, center, radius, Scalar(0, 0, 255), 2);
            circle(displayImg, center, 2, Scalar(0, 255, 0), 3);

            // 添加序号标注
            string label = to_string(completeCircleCount);

            // 计算文字显示位置：默认放在圆心正上方
            Point textPos(center.x - 10, center.y - radius - 10);

            // 如果圆心太靠上，文字会超出图像，则改放在圆心正下方
            if (textPos.y < 15) {
                textPos = Point(center.x - 10, center.y + radius + 20);
            }

            // 绘制文字（黄色，字号0.7，线宽2）
            putText(displayImg, label, textPos, FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 255, 255), 2);
        }
    }

    // 5. 输出结果
    cout << "完整的圆形总数: " << completeCircleCount << endl;

    // 在图像左上角添加总数说明
    putText(displayImg, "Total Complete: " + to_string(completeCircleCount),
        Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 255), 2);

    // 6. 显示结果
    imshow("Complete Circles Count", displayImg);
    waitKey(0);

    return 0;
}