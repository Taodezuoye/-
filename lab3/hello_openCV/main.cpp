#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>
#include <vector>
#include <algorithm>
using namespace cv;
using namespace std;

int main()
{
    string srcPath = "E:/jiqishijue/zuoye/lab3/3.jpg";
    string saveCanny = "E:/jiqishijue/zuoye/lab3/canny_result.jpg";
    string saveLine = "E:/jiqishijue/zuoye/lab3/line_result.jpg";

    Mat src = imread(srcPath);
    if (src.empty())
    {
        cout << "图片读取失败！检查路径：" << srcPath << endl;
        return -1;
    }
    Mat dst = src.clone();

    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);

    Mat blur;
    GaussianBlur(gray, blur, Size(3, 3), 1.0);

    Mat edges;
    Canny(blur, edges, 30, 100);
    imwrite(saveCanny, edges);  // 保存边缘图

    vector<Vec4i> lines;
    HoughLinesP(
        edges,
        lines,
        1,
        CV_PI / 180,
        40,
        35,
        12
    );

    vector<Vec4i> candidateLines;
    for (auto& l : lines)
    {
        int x1 = l[0], y1 = l[1];
        int x2 = l[2], y2 = l[3];
        double dx = x2 - x1;
        double dy = y2 - y1;
        double len = sqrt(dx * dx + dy * dy);
        // 只保留足够长的线段，过滤内部小孔、螺丝孔短线
        if (len > 40)
        {
            candidateLines.push_back(l);
        }
    }

    // 按线段中点y坐标排序，取最靠上、最靠下两条长边（器件两条外侧主边）
    sort(candidateLines.begin(), candidateLines.end(), [](const Vec4i& a, const Vec4i& b) {
        double ya = (a[1] + a[3]) / 2.0;
        double yb = (b[1] + b[3]) / 2.0;
        return ya < yb;
        });

    if (candidateLines.size() >= 2)
    {
        Vec4i topLine = candidateLines.front();
        Vec4i bottomLine = candidateLines.back();
        line(dst, Point(topLine[0], topLine[1]), Point(topLine[2], topLine[3]), Scalar(0, 255, 0), 2);
        line(dst, Point(bottomLine[0], bottomLine[1]), Point(bottomLine[2], bottomLine[3]), Scalar(0, 255, 0), 2);
    }

    imwrite(saveLine, dst);

    imshow("canny", edges);
    imshow("src", dst);

    waitKey(0);
    destroyAllWindows();
    return 0;
}
