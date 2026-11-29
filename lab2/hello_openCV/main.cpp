#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

// 采集图像边缘中位像素作为填充背景色
static Vec3b getEdgeMedianColor(const Mat& bgrImg)
{
    vector<uchar> bCh, gCh, rCh;
    bCh.reserve(4096);
    gCh.reserve(4096);
    rCh.reserve(4096);
    const int edgeOffset = 3, sampleWidth = 4;

    for (int y = 0; y < bgrImg.rows; ++y)
    {
        for (int k = 0; k < sampleWidth; ++k)
        {
            if (y >= edgeOffset + sampleWidth && y < bgrImg.rows - edgeOffset - sampleWidth)
            {
                const Vec3b& leftPixel = bgrImg.at<Vec3b>(y, edgeOffset + k);
                const Vec3b& rightPixel = bgrImg.at<Vec3b>(y, bgrImg.cols - 1 - edgeOffset - k);
                bCh.push_back(leftPixel[0]);
                gCh.push_back(leftPixel[1]);
                rCh.push_back(leftPixel[2]);
                bCh.push_back(rightPixel[0]);
                gCh.push_back(rightPixel[1]);
                rCh.push_back(rightPixel[2]);
            }
            else
            {
                for (int x = edgeOffset; x < bgrImg.cols - edgeOffset; x += 3)
                {
                    const Vec3b& pix = bgrImg.at<Vec3b>(y, x);
                    bCh.push_back(pix[0]);
                    gCh.push_back(pix[1]);
                    rCh.push_back(pix[2]);
                }
            }
        }
    }

    auto getMedian = [](vector<uchar>& v)
    {
        nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    };
    return Vec3b(getMedian(bCh), getMedian(gCh), getMedian(rCh));
}

// 加载图像，处理透明通道、灰度图
static Mat loadImageProcess(const string& filePath)
{
    Mat rawImg = imread(filePath, IMREAD_UNCHANGED);
    if (rawImg.empty())
        return rawImg;

    if (rawImg.channels() == 4)
    {
        vector<Mat> chList;
        split(rawImg, chList);
        Mat maskBin, alphaMat;
        threshold(chList[3], maskBin, 200, 255, THRESH_BINARY);
        maskBin.convertTo(alphaMat, CV_32F, 1.0 / 255.0);

        vector<Mat> floatCh, out3Ch(3);
        Mat floatImg;
        rawImg.convertTo(floatImg, CV_32F);
        split(floatImg, floatCh);

        for (int c = 0; c < 3; ++c)
        {
            Mat whiteBg(floatImg.size(), CV_32F, Scalar(255.0));
            out3Ch[c] = floatCh[c].mul(alphaMat) + whiteBg.mul(Scalar(1.0) - alphaMat);
        }
        Mat resImg;
        merge(out3Ch, resImg);
        resImg.convertTo(resImg, CV_8U);
        return resImg(Rect(2, 2, resImg.cols - 4, resImg.rows - 4)).clone();
    }
    if (rawImg.channels() == 1)
    {
        Mat cvtImg;
        cvtColor(rawImg, cvtImg, COLOR_GRAY2BGR);
        return cvtImg;
    }
    return rawImg;
}

// 计算主倾斜角度，范围 (-45,45]，无有效直线返回0
static double calculateSkewAngle(const Mat& srcImg, int& validLineCount)
{
    Mat grayImg, blurImg, edgeImg;
    cvtColor(srcImg, grayImg, COLOR_BGR2GRAY);
    GaussianBlur(grayImg, blurImg, Size(5, 5), 0);
    Canny(blurImg, edgeImg, 50, 150, 3, true);

    const int minSegLen = (int)(0.15 * max(srcImg.cols, srcImg.rows));
    vector<Vec4i> segLines;
    HoughLinesP(edgeImg, segLines, 1, CV_PI / 180.0, 60, minSegLen, 8);

    vector<double> angleHist(181, 0.0);
    const double borderTol = 0.02 * min(srcImg.cols, srcImg.rows);
    validLineCount = 0;

    for (const Vec4i& line : segLines)
    {
        if (line[0] < borderTol && line[2] < borderTol) continue;
        if (line[0] > srcImg.cols - 1 - borderTol && line[2] > srcImg.cols - 1 - borderTol) continue;
        if (line[1] < borderTol && line[3] < borderTol) continue;
        if (line[1] > srcImg.rows - 1 - borderTol && line[3] > srcImg.rows - 1 - borderTol) continue;

        double ang = atan2((double)(line[3] - line[1]), (double)(line[2] - line[0])) * 180.0 / CV_PI;
        while (ang <= -90.0) ang += 180.0;
        while (ang > 90.0) ang -= 180.0;
        if (ang > 45.0) ang -= 90.0;
        if (ang <= -45.0) ang += 90.0;

        double segLength = hypot((double)(line[2] - line[0]), (double)(line[3] - line[1]));
        angleHist[(int)round(ang) + 90] += segLength;
        validLineCount++;
    }
    if (validLineCount == 0)
        return 0.0;

    int peakIndex = 0;
    for (int i = 1; i < 181; ++i)
    {
        if (angleHist[i] > angleHist[peakIndex])
            peakIndex = i;
    }

    double sumWeight = 0.0, sumAngle = 0.0;
    for (int i = peakIndex - 2; i <= peakIndex + 2; ++i)
    {
        if (i < 0 || i > 180) continue;
        sumAngle += angleHist[i] * (i - 90);
        sumWeight += angleHist[i];
    }
    return sumWeight > 0.0 ? sumAngle / sumWeight : (peakIndex - 90);
}

int main()
{
    cout.setf(ios::unitbuf);
    string imgPath = "E:/jiqishijue/zuoye/lab2/2.jpg";
    string savePath = "E:/jiqishijue/zuoye/lab2/result.png";

    Mat src = loadImageProcess(imgPath);
    if (src.empty())
    {
        cout << "Failed to load image: " << imgPath << "\n";
        return -1;
    }
    cout << "---- " << imgPath << " (" << src.cols << "x" << src.rows << ")\n";

    int lineCnt = 0;
    double skewAng = calculateSkewAngle(src, lineCnt);
    cout << "   valid lines: " << lineCnt << ", skew angle " << skewAng << " deg\n";

    Mat outputImg;
    if (abs(skewAng) < 0.2)
    {
        cout << "   image is already horizontal, skip rotation\n";
        outputImg = src.clone();
    }
    else
    {
        const Point2f centerPt(src.cols * 0.5f, src.rows * 0.5f);
        Mat rotMatrix = getRotationMatrix2D(centerPt, skewAng, 1.0);
        double rad = skewAng * CV_PI / 180.0;
        double cosVal = abs(cos(rad)), sinVal = abs(sin(rad));
        int newW = (int)round(src.cols * cosVal + src.rows * sinVal);
        int newH = (int)round(src.cols * sinVal + src.rows * cosVal);

        rotMatrix.at<double>(0, 2) += newW * 0.5 - centerPt.x;
        rotMatrix.at<double>(1, 2) += newH * 0.5 - centerPt.y;

        Vec3b fillColor = getEdgeMedianColor(src);
        warpAffine(src, outputImg, rotMatrix, Size(newW, newH),
            INTER_LINEAR, BORDER_CONSTANT, Scalar(fillColor[0], fillColor[1], fillColor[2]));
    }

    imwrite(savePath, outputImg);
    cout << "   saved " << savePath << " (" << outputImg.cols << "x" << outputImg.rows << ")\n";

    const double scale = min(1.0, 520.0 / max(src.cols, src.rows));
    Mat showSrc, showRes;
    resize(src, showSrc, Size(), scale, scale, INTER_AREA);
    resize(outputImg, showRes, Size(), scale, scale, INTER_AREA);
    imshow("原图", showSrc);
    imshow("校正结果", showRes);

    cout << "Press any key to close windows\n";
    waitKey(0);
    destroyAllWindows();
    return 0;
}
