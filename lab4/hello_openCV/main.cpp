#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>

using namespace cv;
using namespace std;

// 判断是否是整张图像的外框轮廓
bool isImageBorderRect(const Rect& r, int cols, int rows, int margin = 6)
{
    int borderCount = 0;
    if (r.x <= margin) borderCount++;
    if (r.x + r.width >= cols - 1 - margin) borderCount++;
    if (r.y <= margin) borderCount++;
    if (r.y + r.height >= rows - 1 - margin) borderCount++;

    // 至少贴三边，并且面积接近整张图，才认为是图像外框
    double imageArea = static_cast<double>(cols) * rows;
    double rectArea = static_cast<double>(r.width) * r.height;

    return (borderCount >= 3 && rectArea > imageArea * 0.5);
}

int main()
{
    string img_path = "E:/jiqishijue/zuoye/lab4/4.jpg";
    string save_path = "E:/jiqishijue/zuoye/lab4/result.jpg";

    Mat src = imread(img_path);
    if (src.empty())
    {
        cout << "图片读取失败！检查路径：" << img_path << endl;
        return -1;
    }

    Mat gray, blurred, edge;
    cvtColor(src, gray, COLOR_BGR2GRAY);

    GaussianBlur(gray, blurred, Size(5, 5), 1.2);
    Canny(blurred, edge, 25, 80);

    Mat result = src.clone();

    // ========== 1. 霍夫检测主要直线 ==========
    vector<Vec4i> lines;
    HoughLinesP(edge, lines,
        1,
        CV_PI / 180,
        22,
        10,
        14);

    vector<Vec4i> hLines;

    for (size_t i = 0; i < lines.size(); i++)
    {
        Vec4i l = lines[i];
        double angle = atan2(l[3] - l[1], l[2] - l[0]) * 180 / CV_PI;
        if (angle < 0) angle += 180;

        bool isHorizontal = (angle < 12) || (angle > 168);
        bool isVertical = (angle > 78) && (angle < 102);

        if (!isHorizontal && !isVertical)
            continue;

        double len = hypot(l[2] - l[0], l[3] - l[1]);

        // 保留有效横线和竖线，不再按贴边删除
        if ((isHorizontal && len >= 18) || (isVertical && len >= 12))
        {
            hLines.push_back(l);
        }
    }

    // 画霍夫检测到的直线：全部红线
    for (auto& l : hLines)
    {
        line(result, Point(l[0], l[1]), Point(l[2], l[3]), Scalar(0, 0, 255), 2, LINE_AA);
    }

    // ========== 2. 用轮廓补中间矩形和右侧竖边 ==========
    vector<vector<Point>> contours;
    findContours(edge, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    for (size_t i = 0; i < contours.size(); i++)
    {
        Rect r = boundingRect(contours[i]);

        // 排除太小的噪声和圆孔
        if (r.area() < 200 || r.height < 10)
            continue;

        // 只排除真正的整张图外框，不再误杀工件边缘
        if (isImageBorderRect(r, src.cols, src.rows, 6))
        {
            continue;
        }

        // 条件1：中间黑色矩形，四条边全部红线
        if (r.width > 60 && r.height > 20 && r.width > r.height)
        {
            line(result, Point(r.x, r.y), Point(r.x + r.width, r.y), Scalar(0, 0, 255), 2, LINE_AA);
            line(result, Point(r.x, r.y + r.height), Point(r.x + r.width, r.y + r.height), Scalar(0, 0, 255), 2, LINE_AA);
            line(result, Point(r.x, r.y), Point(r.x, r.y + r.height), Scalar(0, 0, 255), 2, LINE_AA);
            line(result, Point(r.x + r.width, r.y), Point(r.x + r.width, r.y + r.height), Scalar(0, 0, 255), 2, LINE_AA);
        }

        // 条件2：右侧细长竖直边缘，全部红线
        if (r.height > 30 && r.width < 25 && r.height > r.width * 1.5)
        {
            line(result, Point(r.x, r.y), Point(r.x, r.y + r.height), Scalar(0, 0, 255), 2, LINE_AA);
            line(result, Point(r.x + r.width, r.y), Point(r.x + r.width, r.y + r.height), Scalar(0, 0, 255), 2, LINE_AA);
        }
    }

    imwrite(save_path, result);
    cout << "结果已保存至：" << save_path << endl;

    imshow("Canny边缘图", edge);
    imshow("直线检测结果", result);

    waitKey(0);
    destroyAllWindows();
    return 0;
}
