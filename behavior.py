"""
behavior tracking for representational drift project

eye tracking written 2021
whisker motion energy written nov-dec 2026

DMM
"""

import os
import sys
import glob
import json
import argparse
import cv2
import numpy as np
import tifffile
import matplotlib.patches as mpatches
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from tqdm import tqdm
import matplotlib.pyplot as plt
import scipy.stats
from matplotlib.widgets import PolygonSelector
from matplotlib.path import Path as MplPath

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'utils'))
from files import write_h5
from gui_funcs import select_directory


def open_dlc_h5(dlc_path, h5key=None):
    if h5key is None:
        pts = pd.read_hdf(dlc_path)
    else:
        pts = pd.read_hdf(dlc_path, key=h5key)
    pts.columns = [' '.join(col[:][1:3]).strip() for col in pts.columns.values]
    pts = pts.rename(columns={pts.columns[n]: pts.columns[n].replace(' ', '_') for n in range(len(pts.columns))})
    pt_loc_names = pts.columns.values
    return pts, pt_loc_names


def fit_ellipse(x, y):

        meanX = np.mean(x)
        meanY = np.mean(y)
        x = x - meanX
        y = y - meanY

        X = np.array([x**2, x*y, y**2, x, y])
        X = np.stack(X).T
        a = np.dot(np.sum(X, axis=0), np.linalg.pinv(np.matmul(X.T,X)))

        a, b, c, d, e = a[0], a[1], a[2], a[3], a[4]

        Q = np.array([[a, b/2],[b/2, c]])
        eig_val, eig_vec = np.linalg.eig(Q)

        if eig_val[0] < eig_val[1]:
            angle_to_x = np.arctan2(eig_vec[1,0], eig_vec[0,0])
        else:
            angle_to_x = np.arctan2(eig_vec[1,1], eig_vec[0,1])

        angle_from_x = angle_to_x
        orientation_rad = 0.5 * np.arctan2(b, (c-a))
        cos_phi = np.cos(orientation_rad)
        sin_phi = np.sin(orientation_rad)

        a, b, c, d, e = [
            a*cos_phi**2 - b*cos_phi*sin_phi + c*sin_phi**2,
            0,
            a*sin_phi**2 + b*cos_phi*sin_phi + c*cos_phi**2,
            d*cos_phi - e*sin_phi,
            d*sin_phi + e*cos_phi
            ]

        meanX, meanY = [cos_phi*meanX - sin_phi*meanY,
                        sin_phi*meanX + cos_phi*meanY]

        test = a*c

        if test > 0:

            if a<0:
                a, c, d, e = [-a, -c, -d, -e]

            X0 = meanX - d/2/a
            Y0 = meanY - e/2/c
            F = 1 + (d**2)/(4*a) + (e**2)/(4*c)
            a = np.sqrt(F/a)
            b = np.sqrt(F/c)
            long_axis = 2*np.maximum(a,b)
            short_axis = 2*np.minimum(a,b)

            R = np.array([[cos_phi, sin_phi], [-sin_phi, cos_phi]])
            P_in = R @ np.array([[X0],[Y0]])
            X0_in = P_in[0][0]
            Y0_in = P_in[1][0]

            ellipse_dict = {
                'X0':X0,
                'Y0':Y0,
                'F':F,
                'a':a,
                'b':b,
                'long_axis':long_axis/2,
                'short_axis':short_axis/2,
                'angle_to_x':angle_to_x,
                'angle_from_x':angle_from_x,
                'cos_phi':cos_phi,
                'sin_phi':sin_phi,
                'X0_in':X0_in,
                'Y0_in':Y0_in,
                'phi':orientation_rad
            }

        else:

            dict_keys = ['X0','Y0','F','a','b','long_axis',
                         'short_axis','angle_to_x','angle_from_x',
                         'cos_phi','sin_phi','X0_in','Y0_in','phi']
            dict_vals = list(np.ones([len(dict_keys)]) * np.nan)

            ellipse_dict = dict(zip(dict_keys, dict_vals))
        
        return ellipse_dict


def apply_liklihood_thresh(x, l, threshold=0.99):

    thresh_arr = (l>threshold).astype(float).values
    x_vals1 = x.copy().values

    x_vals2 = pd.DataFrame((x_vals1 * thresh_arr), columns=x.columns)
    x_vals2[x_vals2==0.] = np.nan

    x_vals = x_vals2.copy()

    return x_vals


def split_xyl(xyl):
    names = list(xyl.columns.values)

    x_locs = []
    y_locs = []
    l_locs = []

    for loc_num in range(0, len(names)):
        loc = names[loc_num]
        if '_x' in loc:
            x_locs.append(loc)
        elif '_y' in loc:
            y_locs.append(loc)
        elif 'likeli' in loc:
            l_locs.append(loc)

    x_vals = xyl[x_locs]
    y_vals = xyl[y_locs]
    l_vals = xyl[l_locs]

    return x_vals, y_vals, l_vals


def track_pupil(rec_dir, eye_dlc_h5):

    eye_dist_thresh = 20
    eye_pxl2cm = 24
    likelihood_thresh = 0.6
    eye_trackable_N = 6
    eye_calibration_N = 8
    eye_ellipse_thresh = 0.85

    pdf_name = 'eye_tracking_figs.pdf'
    pdf = PdfPages(os.path.join(rec_dir, pdf_name))

    xyl, _ = open_dlc_h5(eye_dlc_h5)
    x_vals, y_vals, likelihood = split_xyl(xyl)

    x_vals = apply_liklihood_thresh(
        x_vals, likelihood, threshold=likelihood_thresh
    )
    y_vals = apply_liklihood_thresh(
        y_vals, likelihood, threshold=likelihood_thresh
    )

    pupil_count = np.sum(likelihood >= likelihood_thresh, 1)
    usegood_eye = pupil_count >= eye_trackable_N
    usegood_eyecalib = pupil_count >= eye_calibration_N

    print(' !!  N={}/{} frames dropped for not meeting required number of tracked points ({}).'.format(
        np.sum(~usegood_eye), len(pupil_count), eye_trackable_N
    ))

    std_thresh_x = np.empty(np.shape(x_vals))
    std_thresh_y = np.empty(np.shape(y_vals))

    for point_loc in range(0,np.size(x_vals, 1)):
        _val = x_vals.iloc[:,point_loc]
        std_thresh_x[:,point_loc] = (np.abs(np.nanmean(_val) - _val) / eye_pxl2cm) > eye_dist_thresh

    for point_loc in range(0,np.size(x_vals, 1)):
        _val = y_vals.iloc[:,point_loc]
        std_thresh_y[:,point_loc] = (np.abs(np.nanmean(_val) - _val) / eye_pxl2cm) > eye_dist_thresh

    std_thresh_x = np.nanmean(std_thresh_x, 1)
    std_thresh_y = np.nanmean(std_thresh_y, 1)
    x_vals[std_thresh_x > 0] = np.nan
    y_vals[std_thresh_y > 0] = np.nan

    num_removed_for_dist_std = np.sum((std_thresh_x > 0) * (std_thresh_y > 0))
    print(' !!  N={}/{} frames dropped for distance std threshold.'.format(num_removed_for_dist_std, np.size(x_vals, 0)))

    ellipse = np.empty([len(usegood_eye), 14])

    cols = [
        'X0',              
        'Y0',              
        'F',               
        'a',               
        'b',               
        'long_axis',       
        'short_axis',      
        'angle_to_x',      
        'angle_from_x',    
        'cos_phi',         
        'sin_phi',          
        'X0_in',            
        'Y0_in',            
        'phi'               
    ]

    linalgerror = 0
    for step in tqdm(range(0,len(usegood_eye))):
        
        if usegood_eye[step] == True:
            
            try:

                e_t = fit_ellipse(x_vals.iloc[step].values,
                                        y_vals.iloc[step].values)
                
                ellipse[step] = [
                    e_t['X0'],                 
                    e_t['Y0'],                 
                    e_t['F'],                  
                    e_t['a'],                  
                    e_t['b'],                  
                    e_t['long_axis'],          
                    e_t['short_axis'],         
                    e_t['angle_to_x'],         
                    e_t['angle_from_x'],       
                    e_t['cos_phi'],            
                    e_t['sin_phi'],             
                    e_t['X0_in'],               
                    e_t['Y0_in'],               
                    e_t['phi']                  
                ]
            
            except np.linalg.LinAlgError as e:

                linalgerror = linalgerror + 1
                ellipse[step] = list(np.ones([len(cols)]) * np.nan)
        
        elif usegood_eye[step] == False:

            ellipse[step] = list(np.ones([len(cols)]) * np.nan)

    print('LinAlg error count = ' + str(linalgerror))

    ellipticity_test = ((ellipse[:,6] / ellipse[:,5]) < eye_ellipse_thresh)
    usegood_ellipcalb = np.where((usegood_eyecalib == True) & ellipticity_test)

    num_removed_for_ellipticity = np.sum(~ellipticity_test)
    print(' !!  N={}/{} frames dropped because of ellipticity threshold.'.format(num_removed_for_ellipticity, np.sum(usegood_eyecalib)))
    
    f_lim = 50000
    if np.size(usegood_ellipcalb,1) > f_lim:
        shortlist = sorted(np.random.choice(usegood_ellipcalb[0],
                            size=f_lim, replace=False))
    else:
        shortlist = usegood_ellipcalb
    
    A = np.vstack([np.cos(ellipse[shortlist,7]),
                    np.sin(ellipse[shortlist,7])])
    b = np.expand_dims(np.diag(A.T @ np.squeeze(ellipse[shortlist, 11:13].T)), axis=1)
    cam_cent = np.linalg.inv(A @ A.T) @ A @ b
    
    ellipticity = (ellipse[shortlist,6] / ellipse[shortlist,5]).T
    
    try:
        scale = np.nansum(np.sqrt(1 - (ellipticity)**2) *\
        (np.linalg.norm(ellipse[shortlist, 11:13] - cam_cent.T, axis=0)))\
        / np.sum(1 - (ellipticity)**2)
    
    except ValueError:
        scale = np.nansum(np.sqrt(1 - (ellipticity)**2) *\
        (np.linalg.norm(ellipse[shortlist, 11:13] - cam_cent.T, axis=1)))\
        / np.sum(1 - (ellipticity)**2)
    
                                    
    theta = np.arcsin((ellipse[:,11] - cam_cent[0]) / scale)

                                
    phi = np.arcsin((ellipse[:,12] - cam_cent[1]) / np.cos(theta) / scale)


    ellipse_dict = {
        'theta':list(theta),
        'phi':list(phi),
        'longaxis':list(ellipse[:,5]),
        'shortaxis':list(ellipse[:,6]),
        'X0':list(ellipse[:,11]),
        'Y0':list(ellipse[:,12]),
        'ellipse_phi':list(ellipse[:,7]),
                       
        'cam_center_x': cam_cent[0,0],
        'cam_center_y': cam_cent[1,0]
    }
    
    fig1, [[ax1,ax2,ax3,ax4],[ax5,ax6,ax7,ax8]] = plt.subplots(2,4, figsize=(15,5.5), dpi=300)

                             
    ax1.plot(pupil_count[0:-1:10])
    ax1.set_title('{:.3}% good'.format(np.mean(usegood_eye)*100))
    ax1.set_ylabel('num good pupil points')
    ax1.set_xlabel('every 10th frame')

                                  
    ax2.hist(pupil_count, bins=9, range=(0,9), density=True)
    ax2.set_xlabel('num good eye points')
    ax2.set_ylabel('fraction of frames')

                                     
    ax3.plot(np.rad2deg(theta)[0:-1:10])
    ax3.set_title('theta')
    ax3.set_ylabel('deg')
    ax3.set_xlabel('every 10th frame')

                                   
    ax4.plot(np.rad2deg(phi)[0:-1:10])
    ax4.set_title('phi')
    ax4.set_ylabel('deg')
    ax4.set_xlabel('every 10th frame')

    fig_dwnsmpl = 100

    try:
                             
        ax5.hist(ellipticity, density=True)
        ax5.set_title('ellipticity; thresh='+str(eye_ellipse_thresh))
        ax5.set_ylabel('ellipticity')
        ax5.set_xlabel('fraction of frames')
        
                                     
        w = ellipse[:,7]

        artc_x = []
        artc_y = []

        for i in range(0,len(usegood_ellipcalb)):

            _show = usegood_ellipcalb[i::fig_dwnsmpl]

            ax6.plot((ellipse[_show,11] + [-5 * np.cos(w[_show]),\
                        5 * np.cos(w[_show])]),\
                        (ellipse[_show,12] + [-5*np.sin(w[_show]),\
                        5*np.sin(w[_show])]))
            artc_x.append((ellipse[_show,11] + [-5 * np.cos(w[_show]),5*np.cos(w[_show])]))
            artc_y.append((ellipse[_show,12] + [-5*np.sin(w[_show]), 5*np.sin(w[_show])]))

        ax6.plot(cam_cent[0], cam_cent[1], 'r*')
        ax6.set_title('eye axes relative to center')


    except Exception as e:
        print('Figure error in plots of ellipticity and axes relative to center')
        print(e)
        
    try:
        
        xvals = np.linalg.norm(ellipse[usegood_eyecalib, 11:13].T - cam_cent, axis=0)

        yvals = scale * np.sqrt( 1 - (ellipse[usegood_eyecalib, 6]\
                                    / ellipse[usegood_eyecalib, 5]) **2)

        calib_mask = ~np.isnan(xvals) & ~np.isnan(yvals)

        slope, _, r_value, _, _ = scipy.stats.linregress(xvals[calib_mask],
                                                            yvals[calib_mask].T)
    
    except ValueError:
        print('No good frames that meet criteria... check DLC tracking!')

    ellipse_dict['scale'] = float(scale)
    ellipse_dict['regression_r'] = float(r_value)
    ellipse_dict['regression_m'] = float(slope)

    try:
        ax7.plot(xvals[::fig_dwnsmpl],
                    yvals[::fig_dwnsmpl], '.', markersize=1)
        ax7.plot(np.linspace(0,50), np.linspace(0,50), 'r')
        ax7.set_title('scale={:.3} r={:.3} m={:.3}'.format(scale, r_value, slope))
        ax7.set_xlabel('pupil camera dist')
        ax7.set_ylabel('scale * ellipticity')

                                      
        delta = (cam_cent - ellipse[:, 11:13].T)

        _useec = usegood_eyecalib[::fig_dwnsmpl]
        _use3 = np.squeeze(usegood_ellipcalb)[::fig_dwnsmpl]

        ax8.plot(np.linalg.norm(delta[:,_useec], 2, axis=0),\
                ((delta[0, _useec].T * np.cos(ellipse[_useec, 7]))\
                + (delta[1, _useec].T * np.sin(ellipse[_useec, 7])))\
                / np.linalg.norm(delta[:, _useec], 2, axis=0).T,\
                'y.', markersize=1)

        ax8.plot(np.linalg.norm(delta[:,_use3], 2, axis=0),\
                ((delta[0, _use3].T * np.cos(ellipse[_use3,7]))\
                + (delta[1, _use3].T * np.sin(ellipse[_use3, 7])))\
                / np.linalg.norm(delta[:, _use3], 2, axis=0).T,\
                'r.', markersize=1)

        ax8.set_title('camera center calibration')
        ax8.set_ylabel('abs([PC-EC]).[cos(w);sin(w)]')
        ax8.set_xlabel('abs(PC-EC)')

        patch0 = mpatches.Patch(color='y', label='all pts')
        patch1 = mpatches.Patch(color='y', label='calibration pts')
        plt.legend(handles=[patch0, patch1])

    except Exception as e:
        print(e)
        print('Error in scale, center, and calibration figures. Skipping these for now')
    
    fig1.tight_layout()
    pdf.savefig()
    plt.close()

    pdf.close()

    for k,v in ellipse_dict.items():
        ellipse_dict[k] = np.array(v)

    ellipse_dict['axes_rel_cent_x'] = artc_x
    ellipse_dict['axes_rel_cent_y'] = artc_y
    ellipse_dict['camcent'] = cam_cent

    return xyl, ellipse_dict


def find_eyecam_files(dirpath):

    videos = glob.glob(os.path.join(dirpath, 'eyecam_*.mp4'))
    if len(videos) == 0:
        raise FileNotFoundError('No eyecam_*.mp4 in {}'.format(dirpath))
    video_path = max(videos, key=os.path.getmtime)
    if len(videos) > 1:
        print(' !!  {} eyecam videos in {}, using the most recent: {}'.format(
            len(videos), dirpath, os.path.basename(video_path)))

    base = os.path.splitext(video_path)[0]
    paths = {
        'video': video_path,
        'timestamps': base + '_timestamps.csv',
        'settings': base + '_settings.json',
    }
    for k, p in paths.items():
        if not os.path.isfile(p):
            raise FileNotFoundError('Missing eyecam {} file: {}'.format(k, p))

    return paths


def load_eyecam_timing(paths):

    with open(paths['settings'], 'r') as f:
        settings = json.load(f)
    fps = settings['fps']

    ts = pd.read_csv(paths['timestamps'])
    n_saved = len(ts)
    if settings.get('n_frames') is not None and settings['n_frames'] != n_saved:
        print(' !!  settings says n_frames={} but timestamps has {} rows.'.format(
            settings['n_frames'], n_saved))

    cam_t = ts['cam_time_s'].values
    host_t = ts['host_time_s'].values

    dt = np.diff(cam_t)
    med_dt = np.median(dt)
    if np.abs(med_dt * fps - 1) > 0.01:
        print(' !!  median frame interval {:.5f} s does not match fps={:.4f} from settings.'.format(
            med_dt, fps))
        
    steps = np.maximum(1, np.round(dt * fps).astype(int))
    frame_idx = np.concatenate([[0], np.cumsum(steps)])
    n_full = int(frame_idx[-1]) + 1

    valid = np.zeros(n_full, dtype=bool)
    valid[frame_idx] = True

    full_idx = np.arange(n_full)
    timing = {
        'fps': float(fps),
        'n_saved': int(n_saved),
        'n_full': n_full,
        'n_dropped': int(n_full - n_saved),
        'frame_idx': frame_idx,
        'valid': valid, # false where frames dropped
        'cam_time_s': np.interp(full_idx, frame_idx, cam_t),
        'host_time_s': np.interp(full_idx, frame_idx, host_t),  # relative to trigger
        # 1 for frames right after a gap, so a frame-to-frame diff there would span more than one frame
        'gap_before': np.concatenate([[False], steps > 1]),
    }

    print('  {} saved frames, {} dropped ({:.1f}%) by camera clock; settings reported {} by frame ID.'.format(
        n_saved, timing['n_dropped'], 100 * timing['n_dropped'] / n_full, settings.get('n_dropped')))

    return timing, settings


def fill_dropped(arr, timing):
    arr = np.asarray(arr, dtype=float)
    out = np.full((timing['n_full'],) + arr.shape[1:], np.nan)
    out[timing['frame_idx']] = arr
    return out


def track_pupil_wrapper(dirpath, paths=None, timing=None):

    if paths is None:
        paths = find_eyecam_files(dirpath)
    if timing is None:
        timing, _ = load_eyecam_timing(paths)

    vid_base = os.path.splitext(os.path.basename(paths['video']))[0]
    dlc_files = glob.glob(os.path.join(dirpath, vid_base + '*DLC*.h5'))
    if len(dlc_files) == 0:
        raise FileNotFoundError('No DeepLabCut .h5 for {} in {}'.format(vid_base, dirpath))
    eye_dlc_h5 = max(dlc_files, key=os.path.getmtime)

    xyl, ellipse_dict = track_pupil(dirpath, eye_dlc_h5)

    if len(xyl) != timing['n_saved']:
        raise ValueError('DLC tracked {} frames but the timestamps have {}.'.format(
            len(xyl), timing['n_saved']))

    pupil_dict = {}
    for k, v in ellipse_dict.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == timing['n_saved']:
            pupil_dict[k] = fill_dropped(v, timing)
        else:
            pupil_dict[k] = v

    pupil_dict['dlc_points'] = {
        col: fill_dropped(xyl[col].values, timing) for col in xyl.columns
    }
    pupil_dict['dlc_path'] = eye_dlc_h5

    return pupil_dict


def draw_roi(frame, title='Click around whisker pad, then hit enter'):

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(frame, cmap='gray')
    ax.set_title(title)
    ax.axis('off')
    verts = []
    def onselect(v):
        verts[:] = v
    selector = PolygonSelector(ax, onselect, useblit=True)
    def onkey(event):
        if event.key == 'enter' and len(verts) >= 3:
            plt.close(fig)
    fig.canvas.mpl_connect('key_press_event', onkey)
    plt.show()

    if len(verts) < 3:
        raise RuntimeError('No ROI was drawn.')

    verts = np.array(verts)
    yy, xx = np.mgrid[:frame.shape[0], :frame.shape[1]]
    mask = MplPath(verts).contains_points(np.c_[xx.ravel(), yy.ravel()]).reshape(frame.shape)
    del selector

    return verts, mask


def read_video_blocks(video_path, block_size=500):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError('Could not open {}'.format(video_path))

    try:
        while True:
            block = []
            for _ in range(block_size):
                ret, frame = cap.read()
                if not ret:
                    break
                block.append(frame[:, :, 0] if frame.ndim == 3 else frame)
            if len(block) == 0:
                break
            yield np.stack(block)
            if len(block) < block_size:
                break
    finally:
        cap.release()


def read_first_frame(video_path):

    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise IOError('Could not read a frame from {}'.format(video_path))

    return frame[:, :, 0] if frame.ndim == 3 else frame


def whisker_energy(dirpath, paths=None, timing=None, roi=None, n_svd=50, sbin=4, block_size=500):
    
    if paths is None:
        paths = find_eyecam_files(dirpath)
    if timing is None:
        timing, _ = load_eyecam_timing(paths)

    first = read_first_frame(paths['video'])
    if roi is None:
        roi = draw_roi(first, title='{}: click around the whisker pad, then hit Enter'.format(
            os.path.basename(os.path.normpath(dirpath))))
    verts, mask = roi
    if mask.shape != first.shape:
        raise ValueError(' ! ROI mask is {} but frames in {} are {}.'.format(
            mask.shape, paths['video'], first.shape))

    ys, xs = np.where(mask)
    y0, x0 = ys.min(), xs.min()
    h = (ys.max() + 1 - y0) // sbin * sbin
    w = (xs.max() + 1 - x0) // sbin * sbin
    crop_mask = mask[y0:y0+h, x0:x0+w]
    bin_mask = crop_mask.reshape(h//sbin, sbin, w//sbin, sbin).mean(axis=(1, 3)) > 0.5
    n_px = int(bin_mask.sum())

    n_saved = timing['n_saved']
    energy = np.full(n_saved, np.nan)
    motion = np.zeros((n_saved, n_px), dtype=np.float32)

    prev = None
    i = 0
    n_blocks = int(np.ceil(n_saved / block_size))
    for block in tqdm(read_video_blocks(paths['video'], block_size), total=n_blocks):
        crop = block[:, y0:y0+h, x0:x0+w].astype(np.int16)
        n = crop.shape[0]
        if i + n > n_saved:
            raise ValueError(' !!! video has more frames than timestamp file... ({}).'.format(n_saved))

        stack = crop if prev is None else np.concatenate([prev[None], crop])
        d = np.abs(np.diff(stack, axis=0)).astype(np.float32)
        start = i if prev is None else i - 1
        out = slice(start + 1, i + n)

        energy[out] = d[:, crop_mask].mean(axis=1)
        d_bin = d.reshape(d.shape[0], h//sbin, sbin, w//sbin, sbin).mean(axis=(2, 4))
        motion[out] = d_bin[:, bin_mask]

        prev = crop[-1]
        i += n

    if i != n_saved:
        raise ValueError(' ! video has {} frames but timestamps have {} sampls.'.format(i, n_saved))

    bad = timing['gap_before'].copy()
    bad[0] = True
    energy[bad] = np.nan

    # SVD of binned motion energy
    good = ~bad
    avg_motion = motion[good].mean(axis=0)
    centered = motion[good] - avg_motion
    cov = centered.T.astype(np.float64) @ centered
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1][:min(n_svd, n_px)]
    evals = np.clip(evals[order], 0, None)
    U = evecs[:, order].astype(np.float32) # (# pxls, # svd)

    proj = np.full((n_saved, U.shape[1]), np.nan, dtype=np.float32)
    proj[good] = centered @ U

    masks = np.zeros((U.shape[1],) + bin_mask.shape, dtype=np.float32)
    masks[:, bin_mask] = U.T
    avg_img = np.zeros(bin_mask.shape, dtype=np.float32)
    avg_img[bin_mask] = avg_motion

    whisk_energy = {
        'motion_energy': fill_dropped(energy, timing),
        'motion_svd': fill_dropped(proj, timing),
        'motion_masks': masks,
        'singular_values': np.sqrt(evals),
        'avg_motion': avg_img,
        'roi_vertices': verts,
        'roi_mask': mask,
        'roi_bbox': np.array([x0, y0, w, h]),
        'sbin': sbin,
    }

    return whisk_energy


STIMULI = ['gratings', 'antelopes', 'meerkats', 'sparse_noise']


def main(session_path):

    session_path = os.path.abspath(session_path)
    roi = None # reuse after it's drawn for the first time...
    # assumed camera doesn't move between recordings

    for stim in STIMULI:

        dirpath = os.path.join(session_path, stim)
        if not os.path.isdir(dirpath):
            print(' !! {}: not found, skipping'.format(stim))
            continue
        print(' ...  {}'.format(stim))

        paths = find_eyecam_files(dirpath)
        timing, settings = load_eyecam_timing(paths)

        if roi is None:
            roi = draw_roi(read_first_frame(paths['video']),
                           title='{} click around the whisker pad, then hit enter'.format(stim))
        whisk = whisker_energy(dirpath, paths=paths, timing=timing, roi=roi)

        try:
            pupil = track_pupil_wrapper(dirpath, paths=paths, timing=timing)
        except FileNotFoundError as e:
            print(' !!  Skipping pupil tracking: {}'.format(e))
            pupil = None

        out = {
            'timestamps': {
                'cam_time_s': timing['cam_time_s'],
                'host_time_s': timing['host_time_s'],
                'valid': timing['valid'],
                'fps': timing['fps'],
                'n_dropped': timing['n_dropped'],
            },
            'whisker': whisk,
            'video_path': paths['video'],
        }
        if pupil is not None:
            out['pupil'] = pupil

        out_path = os.path.join(dirpath, 'behavior.h5')
        write_h5(out_path, out)
        print('  Saved {}'.format(out_path))


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', default=None, help='Session directory')
    args = parser.parse_args()

    if args.dir is None:
        session_path = select_directory('Select session directory')
    else:
        session_path = args.dir

    main(session_path)
