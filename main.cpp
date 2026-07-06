// ThreadedRTSPFaceDetection.cpp
#include <opencv2/opencv.hpp>
#include <thread>
#include <mutex>
#include <atomic>
#include <vector>
#include <numeric>
#include <iostream>

using namespace cv;
using namespace std;

class DistanceSmoother{
    vector<double> h; size_t m;
public:
    DistanceSmoother(size_t s=20):m(s){}
    double add(double v){
        h.push_back(v);
        if(h.size()>m) h.erase(h.begin());
        double sum=accumulate(h.begin(),h.end(),0.0);
        return sum/h.size();
    }
};

static mutex capMutex,dispMutex;
static Mat latestFrame,displayFrame;
static atomic<bool> running(true);
static const string rtspUrl="rtsp://localhost:9555/try";

void CaptureThread(){
    VideoCapture cap;
    while(running){
        if(!cap.isOpened()){
            if(!cap.open(rtspUrl,CAP_FFMPEG)){ waitKey(1000); continue; }
            cap.set(CAP_PROP_BUFFERSIZE,1);
        }
        Mat f;
        if(!cap.read(f)){ cap.release(); continue; }
        lock_guard<mutex> lk(capMutex);
        latestFrame=f.clone();
    }
}

void DetectionThread(){
    CascadeClassifier cc;
    if(!cc.load("../../data/haarcascade_frontalface_default.xml")){ running=false; return; }
    DistanceSmoother sm(20);
    while(running){
        Mat f;
        {
            lock_guard<mutex> lk(capMutex);
            if(latestFrame.empty()) continue;
            f=latestFrame.clone();
        }
        Mat s,g;
        resize(f,s,Size(),0.5,0.5);
        cvtColor(s,g,COLOR_BGR2GRAY);
        equalizeHist(g,g);
        vector<Rect> faces;
        cc.detectMultiScale(g,faces,1.1,4,CASCADE_SCALE_IMAGE,Size(50,50));
        for(size_t i=0;i<faces.size();++i){
            Rect r(faces[i].x*2,faces[i].y*2,faces[i].width*2,faces[i].height*2);
            rectangle(f,r,Scalar(0,255,0),2);
            double d=sm.add((15.0*950.0)/r.width);
            putText(f,format("%.2f m",d/100.0),Point(r.x,r.y-10),FONT_HERSHEY_SIMPLEX,0.7,Scalar(0,255,0),2);
        }
        lock_guard<mutex> lk2(dispMutex);
        displayFrame=f.clone();
    }
}

void DisplayThread(){
    while(running){
        Mat f;
        {
            lock_guard<mutex> lk(dispMutex);
            if(displayFrame.empty()) continue;
            f=displayFrame.clone();
        }
        imshow("Threaded RTSP Face Detection",f);
        char k=(char)waitKey(1);
        if(k==27||k=='q') running=false;
    }
}

int main(){
    thread t1(CaptureThread),t2(DetectionThread),t3(DisplayThread);
    t1.join(); t2.join(); t3.join();
    destroyAllWindows();
    return 0;
}
