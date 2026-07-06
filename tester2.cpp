// OpenCVProject.cpp
// NOTE:
// This is a template based on the discussed optimizations.
// Update the RTSP URL and Haar cascade path if needed.

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <numeric>

using namespace cv;
using namespace std;

class DistanceSmoother
{
    vector<double> history;
    size_t maxSize;
public:
    DistanceSmoother(size_t s=20):maxSize(s){}
    double add(double v)
    {
        history.push_back(v);
        if(history.size()>maxSize)
            history.erase(history.begin());
        double sum=accumulate(history.begin(),history.end(),0.0);
        return sum/history.size();
    }
};

int main()
{
    // cv::ocl::setUseOpenCL(false);

    string rtspUrl="rtsp://localhost:9555/try";

    VideoCapture cap;

    while(true)
    {
        cout<<"Connecting to RTSP..."<<endl;

        if(cap.open(rtspUrl,CAP_FFMPEG))
            break;

        cout<<"Retrying..."<<endl;
        waitKey(2000);
    }

    cap.set(CAP_PROP_BUFFERSIZE,1);
    cap.set(CAP_PROP_OPEN_TIMEOUT_MSEC,3000);
    cap.set(CAP_PROP_READ_TIMEOUT_MSEC,3000);

    CascadeClassifier faceCascade;

    if(!faceCascade.load("../../data/haarcascade_frontalface_default.xml"))
    {
        cout<<"Cannot load Haar cascade"<<endl;
        return -1;
    }

    const double SCALE = 0.5;
    const double FACE_WIDTH_CM=15.0;
    const double FOCAL_LENGTH=950.0;

    DistanceSmoother smoother(20);

    Mat frame,smallFrame,gray;
    TickMeter timer;
    int frameCounter=0;
    double fps=0;

    while(true)
    {
        if(!cap.read(frame))
        {
            cout<<"Frame read failed. Reconnecting..."<<endl;
            cap.release();

            while(!cap.open(rtspUrl,CAP_FFMPEG))
            {
                cout<<"Reconnect failed..."<<endl;
                waitKey(1000);
            }

            cap.set(CAP_PROP_BUFFERSIZE,1);
            continue;
        }

        if(frame.empty())
            continue;

        frameCounter++;

        // if(frameCounter%2!=0)
        // {
        //     imshow("Drone Face Tracking",frame);

        //     char k=(char)waitKey(1);

        //     if(k==27||k=='q')
        //         break;

        //     continue;
        // }

        timer.start();

        resize(frame,
               smallFrame,
               Size(),
               SCALE,
               SCALE,
               INTER_LINEAR);

        cvtColor(smallFrame,
                 gray,
                 COLOR_BGR2GRAY);

        equalizeHist(gray,gray);

        vector<Rect> faces;

        faceCascade.detectMultiScale(
            gray,
            faces,
            1.05,
            3,
            CASCADE_SCALE_IMAGE,
            Size(40,40),
            Size()
        );

        for(size_t i=0;i<faces.size();i++)
        {
            Rect r=faces[i];

            Rect face(
                int(r.x/SCALE),
                int(r.y/SCALE),
                int(r.width/SCALE),
                int(r.height/SCALE));

            if(face.width<70)
                continue;

            rectangle(frame,face,Scalar(0,255,0),2);

            int pixels=max(face.width,face.height);

            double d=(FACE_WIDTH_CM*FOCAL_LENGTH)/pixels;
            d=smoother.add(d);

            putText(frame,
                    format("Dist : %.2f m",d/100.0),
                    Point(face.x,face.y-10),
                    FONT_HERSHEY_SIMPLEX,
                    0.7,
                    Scalar(0,255,0),
                    2);
        }

        timer.stop();

        double ms=timer.getTimeMilli();
        timer.reset();

        if(ms>0)
            fps=1000.0/ms;

        putText(frame,
                format("FPS : %.1f",fps),
                Point(20,35),
                FONT_HERSHEY_SIMPLEX,
                0.8,
                Scalar(0,255,255),
                2);

        imshow("Drone Face Tracking",frame);

        char key=(char)waitKey(1);

        if(key==27||key=='q')
            break;
    }

    cap.release();
    destroyAllWindows();
    return 0;
}
