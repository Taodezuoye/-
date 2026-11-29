#include <opencv2/opencv.hpp>
#include <iostream>
using namespace cv;
using namespace std;

int main()
{
    // 修改为你的图片路径
    Mat img = imread("E:/jiqishijue/count2/2.jpg");
    if (img.empty())
    {
        cout << "图片读取失败！检查路径！" << endl;
        return -1;
    }
    imshow("原始图像", img);

    int height = img.rows;
    int width = img.cols;

    // ========== 1.手动RGB转灰度 (平均法) ==========
    Mat grayMat;
    grayMat.create(height, width, CV_8UC1);
    for (int j = 0; j < height; j++)
    {
        for (int i = 0; i < width; i++)
        {
            int B = img.at<Vec3b>(j, i)[0];
            int G = img.at<Vec3b>(j, i)[1];
            int R = img.at<Vec3b>(j, i)[2];
            int grayValue = (R + G + B) / 3;
            grayMat.at<uchar>(j, i) = grayValue;
        }
    }
    imshow("手动灰度图", grayMat);

    // ========== 2.手动二值化 亮硬币，暗背景 ==========
    Mat binMat;
    binMat.create(height, width, CV_8UC1);
    int TH = 90;
    for (int j = 0; j < height; j++)
    {
        for (int i = 0; i < width; i++)
        {
            if (grayMat.at<uchar>(j, i) >= TH)
            {
                binMat.at<uchar>(j, i) = 255; //硬币（亮）变成白色前景
            }
            else
            {
                binMat.at<uchar>(j, i) = 0;
            }
        }
    }
    imshow("手动二值图", binMat);

    // ========== 3.连通域分析，过滤噪点、边缘干扰，圈硬币计数 ==========
    Mat labels, stats, centroids;
    int numLabels = connectedComponentsWithStats(binMat, labels, stats, centroids, 8, CV_32S);
    Mat result = img.clone();
    int count = 0;
    int border_thresh = 3;

    for (int i = 1; i < numLabels; i++)
    {
        int area = stats.at<int>(i, CC_STAT_AREA);
        int x = stats.at<int>(i, CC_STAT_LEFT);
        int y = stats.at<int>(i, CC_STAT_TOP);
        int w = stats.at<int>(i, CC_STAT_WIDTH);
        int h = stats.at<int>(i, CC_STAT_HEIGHT);
        int cx = static_cast<int>(centroids.at<double>(i, 0));
        int cy = static_cast<int>(centroids.at<double>(i, 1));

        bool isEdgeNoise = (x <= border_thresh) || (y <= border_thresh)
            || (x + w >= binMat.cols - border_thresh)
            || (y + h >= binMat.rows - border_thresh);

        // 面积阈值，硬币面积大，滤除微小噪点
        if (area > 400 && !isEdgeNoise)
        {
            count++;
            rectangle(result, Rect(x, y, w, h), Scalar(0, 0, 255), 2);
            circle(result, Point(cx, cy), 6, Scalar(0, 0, 255), -1);
            putText(result, to_string(count), Point(cx + 10, cy),
                FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 1);
        }
    }

    cout << "硬币总数量：" << count << endl;
    imshow("硬币计数结果", result);

    waitKey(0);
    destroyAllWindows();
    return 0;
}
