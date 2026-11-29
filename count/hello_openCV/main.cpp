#include <opencv2/opencv.hpp>
#include <iostream>

using namespace cv;
using namespace std;

int main()
{
    // 修改为你的图片路径
    Mat src = imread("E:/jiqishijue/count/1.jpg");
    if (src.empty())
    {
        cout << "图片读取失败！检查路径" << endl;
        return -1;
    }

    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);

    // 二值化反转：黑色回形针变为白色前景
    Mat binary;
    threshold(gray, binary, 120, 255, THRESH_BINARY_INV);

    // 形态学开运算去噪
    Mat kernel = getStructuringElement(MORPH_RECT, Size(3, 3));
    morphologyEx(binary, binary, MORPH_OPEN, kernel);

    Mat labels, stats, centroids;
    int numLabels = connectedComponentsWithStats(binary, labels, stats, centroids, 8, CV_32S);

    int count = 0;
    Mat result = src.clone();

    const int border_thresh = 3; // 边缘距离阈值，靠近图片边缘的连通域直接舍弃

    for (int i = 1; i < numLabels; i++)
    {
        int area = stats.at<int>(i, CC_STAT_AREA);
        int x = stats.at<int>(i, CC_STAT_LEFT);
        int y = stats.at<int>(i, CC_STAT_TOP);
        int w = stats.at<int>(i, CC_STAT_WIDTH);
        int h = stats.at<int>(i, CC_STAT_HEIGHT);

        int cx = static_cast<int>(centroids.at<double>(i, 0));
        int cy = static_cast<int>(centroids.at<double>(i, 1));

        // 判断是否贴图像边缘（边框干扰）
        bool isEdgeNoise = (x <= border_thresh) || (y <= border_thresh)
            || (x + w >= binary.cols - border_thresh)
            || (y + h >= binary.rows - border_thresh);

        // 面积过滤 + 排除边缘噪点
        if (area > 150 && !isEdgeNoise)
        {
            count++;
            // 画矩形框圈出回形针（红色框，线宽2）
            rectangle(result, Rect(x, y, w, h), Scalar(0, 0, 255), 2);
            // 中心红点
            circle(result, Point(cx, cy), 6, Scalar(0, 0, 255), -1);
            // 编号文字
            putText(result, to_string(count), Point(cx + 10, cy),
                FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 255, 0), 1);
        }
    }

    cout << "回形针总数量：" << count << endl;

    imshow("原图", src);
    imshow("二值图", binary);
    imshow("圈选+计数结果", result);
    waitKey(0);
    destroyAllWindows();

    return 0;
}
