"""Observed geometry and selected local entrance; no registered template poses."""
import math
import cv2
import numpy as np
from PIL import Image

def draw_debug(result,masks,rgb,frames,folder):
    overlay=rgb.copy();poses=rgb.copy();ports=rgb.copy();rng=np.random.default_rng(8)
    def pixel(p):return tuple(np.rint(frames.project(frames.transform_points(np.asarray(p),'world','camera'))).astype(int))
    def label(im,text,point,color=(255,255,255),scale=.46):
        cv2.putText(im,text,point,cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(im,text,point,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    for number,item in enumerate(result['objects'],1):
        identifier=item['id'];mask=masks[identifier];color=tuple(map(int,rng.integers(60,255,3)))
        overlay[mask]=(.55*overlay[mask]+.45*np.array(color)).astype(np.uint8)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,contours,-1,color,1)
        xy=np.asarray(item['translation_xy_m']);center=pixel(np.r_[xy,.02]);name=item['name']
        label(overlay,f'O{number}',tuple(np.array(center)+[0,-8]),color)
        legend=(820,110+number*52)
        for image in [overlay,poses,ports]:
            label(image,f'O{number} {identifier}',legend,color,.62)
            label(image,f'XY=({xy[0]:.3f},{xy[1]:.3f}) {name}',(legend[0],legend[1]+22),color,.47)
        yaw=(math.atan2(*item['traversals'][0]['entry_direction_xy'][::-1]) if item['traversals'] else 0.);label(poses,f'O{number}',center,color)
        if name=='lift_gate':
            state='OPEN' if item['observed_open'] else 'CLOSED'
            label(poses,f'{state}: bottom {item["observed_bottom_gap_m"]*1000:.1f}mm',tuple(np.array(center)+[0,-25]),color,.5)
        for angle,c in [(yaw,(255,60,60)),(yaw+np.pi/2,(60,120,255))]:
            end=pixel(np.r_[xy+.07*np.array([np.cos(angle),np.sin(angle)]),.02]);cv2.arrowedLine(poses,center,end,c,2,tipLength=.2)
        ts=item.get('traversals',[])
        if ts:
            t=ts[0]
            for key,c in [('entry',(40,255,80)),('exit',(255,80,40))]:
                p=np.asarray(t[key+'_xy_m']);d=np.asarray(t[key+'_direction_xy']);a=pixel(np.r_[p,.008]);b=pixel(np.r_[p+.07*d,.008])
                cv2.circle(ports,a,4,c,-1);cv2.arrowedLine(ports,a,b,c,2,tipLength=.25);label(ports,f'O{number}'+(' A' if key=='entry' else ' B'),a,c,.36)
    for name,c in [('ball',(255,255,255)),('hole',(255,150,40))]:
        if name in result.get('targets',{}):
            p=pixel(result['targets'][name]['position_world_m']);cv2.circle(ports,p,5,c,-1);label(ports,name,p,c)
    route=result.get('route',{})
    routeim=rgb.copy();chain=route.get('components',[])
    if route.get('status')=='OK':
        cursor=np.asarray(result['targets']['ball']['position_world_m'])[:2]
        for index,t in enumerate(chain):
            entry=np.asarray(t['entry_xy_m']);cv2.arrowedLine(routeim,pixel(np.r_[cursor,.01]),pixel(np.r_[entry,.01]),(255,40,220),3,tipLength=.1)
            path=np.asarray(t['path_xy_m']);uv=np.array([pixel(np.r_[p,.01]) for p in path],np.int32);cv2.polylines(routeim,[uv],False,(255,40,220),3)
            label(routeim,f'R{index+1}',pixel(np.r_[entry,.035]),(255,80,240));cursor=np.asarray(t['exit_xy_m'])
            for key,color in [('entry',(40,255,80)),('exit',(255,80,40))]:
                p=np.asarray(t[key+'_xy_m']);d=np.asarray(t[key+'_direction_xy'])
                a=pixel(np.r_[p,.008]);b=pixel(np.r_[p+.065*d,.008]);cv2.circle(routeim,a,4,color,-1);cv2.arrowedLine(routeim,a,b,color,2,tipLength=.25)
                label(routeim,f'R{index+1} '+('IN' if key=='entry' else 'OUT'),tuple(np.array(a)+[4,-5]),color,.4)
            label(routeim,f'R{index+1} '+t['object_id'],(820,140+index*35),(255,80,240),.65)
        hole=np.asarray(result['targets']['hole']['position_world_m'])[:2];cv2.arrowedLine(routeim,pixel(np.r_[cursor,.01]),pixel(np.r_[hole,.01]),(255,40,220),3,tipLength=.1)
    label(routeim,'ROUTE: '+route.get('status','not searched')+' | gate timing not planned',(30,35),(255,80,240),.8)
    label(ports,'A/B: coarse observed ports; selected IN/OUT in route view',(800,65),(255,255,255),.52)
    for name,im in [('segmentation_overlay',overlay),('poses_overlay',poses),('ports_overlay',ports),('route_overlay',routeim)]:Image.fromarray(im).save(folder/(name+'.png'),compress_level=1)
    draw_first_entry(result,rgb,frames,folder)
    crop=result['field_crop_xyxy'];cropped=Image.fromarray(routeim).crop(tuple(crop));cropped.resize((1600,round(1600*cropped.height/cropped.width))).save(folder/'route_crop.png',compress_level=1)
    draw_bev(result,folder)
    for identifier,mask in masks.items():Image.fromarray(mask.astype(np.uint8)*255).save(folder/'masks'/(identifier+'.png'),compress_level=1)


def draw_bev(result,folder):
    prior=result['scene']['geometry_priors'];lo,hi=np.array(prior['field_bounds_xy']);scale=550.
    width=int((hi[0]-lo[0])*scale)+400;height=int((hi[1]-lo[1])*scale)+100
    image=np.full((height,width,3),245,np.uint8)
    def uv(p):return (int(30+(p[0]-lo[0])*scale),int(45+(hi[1]-p[1])*scale))
    cv2.rectangle(image,uv([lo[0],hi[1]]),uv([hi[0],lo[1]]),(185,220,185),-1)
    rng=np.random.default_rng(8)
    chosen={t['object_id']:t for t in result.get('route',{}).get('components',[])}
    for index,obj in enumerate(result['objects'],1):
        color=tuple(map(int,rng.integers(60,220,3)))
        for polygon in obj['footprint_xy_m']:cv2.fillPoly(image,[np.array([uv(p) for p in polygon],np.int32)],color)
        center=uv(obj['translation_xy_m']);cv2.putText(image,f'O{index}',center,cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),2)
        for t in ([chosen[obj['id']]] if obj['id'] in chosen else obj.get('traversals',[])[:1]):
            for key,c in [('entry',(0,150,0)),('exit',(220,40,0))]:
                p=np.array(t[key+'_xy_m']);d=np.array(t[key+'_direction_xy']);cv2.arrowedLine(image,uv(p),uv(p+.08*d),c,2,tipLength=.25)
        line=f'O{index} {obj["name"]}'
        cv2.putText(image,line,(int(30+(hi[0]-lo[0])*scale)+12,35+index*45),cv2.FONT_HERSHEY_SIMPLEX,.48,(20,20,20),1,cv2.LINE_AA)
    for name in ['ball','hole']:
        if name in result['targets']:
            p=result['targets'][name]['position_world_m'];cv2.circle(image,uv(p),6,(20,20,20),-1);cv2.putText(image,name,uv(np.array(p[:2])+[.02,.02]),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
    route=result.get('route',{})
    if route.get('status')=='OK':
        cursor=np.array(result['targets']['ball']['position_world_m'])[:2]
        for t in route['components']:
            entry=t['entry_xy_m'];cv2.arrowedLine(image,uv(cursor),uv(entry),(210,0,180),3,tipLength=.1)
            cv2.polylines(image,[np.array([uv(p) for p in t['path_xy_m']],np.int32)],False,(210,0,180),3);cursor=t['exit_xy_m']
        cv2.arrowedLine(image,uv(cursor),uv(result['targets']['hole']['position_world_m']),(210,0,180),3,tipLength=.1)
    cv2.putText(image,'Observed XY map | '+route.get('status',''),(30,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(20,20,20),2)
    Image.fromarray(image).save(folder/'world_xy_debug.png',compress_level=1)


def draw_first_entry(result,rgb,frames,folder):
    fine=result['route'].get('first_entry_refinement')
    if fine is None:return
    image=rgb.copy()
    def pixel(p):
        return tuple(np.rint(frames.project(frames.transform_points(np.r_[p,.008],'world','camera'))).astype(int))
    p=np.array(fine['entry_xy_m']);t=np.array(fine['entry_direction_xy'])
    a=pixel(p);b=pixel(p+.08*t);coarse=pixel(fine['coarse_entry_xy_m'])
    cv2.circle(image,coarse,8,(255,210,0),2)
    cv2.arrowedLine(image,a,b,(255,40,40),3,tipLength=.2)
    cv2.circle(image,a,7,(0,0,0),-1);cv2.circle(image,a,5,(255,0,0),-1)
    cv2.putText(image,'First entrance: red refined / yellow coarse',(30,40),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,40,40),2)
    Image.fromarray(image).save(folder/'first_entry_overlay.png',compress_level=1)
    u,v=a;w,h=image.shape[1],image.shape[0]
    Image.fromarray(image).crop((max(0,u-140),max(0,v-140),min(w,u+140),min(h,v+140))).resize((840,840)).save(folder/'first_entry_detail.png',compress_level=1)
