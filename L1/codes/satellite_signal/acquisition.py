import numpy as np
from fractions import Fraction
import math
import scipy.constants as sciconst
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d
from mpl_toolkits.mplot3d import Axes3D
from scipy.fftpack import fft
import scipy.signal as signal
from sk_dsp_comm import fec_conv as fec     #pip/pip3 install scikit-dsp-comm
from numpy_ringbuffer import RingBuffer
from random import *
from ldpc import bp_decoder
from scipy.interpolate import interp1d
from scipy.signal import correlate


def navic_pcps_acquisition(x, prnSeq_pilot, prnSeq_data, fs, fSearch,coherent_integ, non_coherent_integ, K1,if_frequency,threshold=100):

    """Performs PCPS (Parallel Code Phase Search using FFT algorithm) acquisition

    :param x: Input signal buffer
    :param prnSeq_data: Sampled PRN sequence of data channel of satellite being searched
    :param prnSeq_pilot: Sampled PRN sequence of pilot channel of satellite being searched
    :param prnSeq_pilot_overlay: Sampled PRN sequence of pilot overlay of satellite being searched
    :param fs: Sampling rate
    :param fSearch: Array of Doppler frequencies to search
    :param threshold: Threshold value above which satellite is considered as visible/acquired, defaults to 0
    :return status, codeShift, dopplerShift: status is 'True' or 'False' for signal acquisition. In the case of staus being 'True', it provides coarse estimations of code phase and Doppler shift.
    """
    
    ts = 1/fs
    t_subcarrier = np.arange(K1)*ts
    phase1 = 0
    phase2 = 0
    
    #Multiply the pilot and overlay code sequence with Subcarrier
    fsc = 1.023e6  # Subcarrier1 - 1.023MHz
    
    pilotSig = (1-2*prnSeq_pilot)
    dataSig = (1-2*prnSeq_data)
    
    alpha = (6/11)**0.5
    beta = (4/110)**0.5
    gamma = (4/11)**0.5
    eeta = (6/110)**0.5
    
    N = fSearch.shape[0]
    max_of_max = 0
    max_of_max_d = 0
    fDev = 0
    tau = 0
    subCarrier_boc11 = np.sign(np.sin(2*np.pi*fsc*t_subcarrier+phase1))
    subCarrier_boc61 = np.sign(np.sin(2*np.pi*6*fsc*t_subcarrier+phase2))
                
    BocPilotSig1 = pilotSig * subCarrier_boc11
    BocDataSig1 = dataSig * subCarrier_boc11
    BocPilotsig6 = pilotSig * subCarrier_boc61
    interplexSig = BocPilotSig1* BocDataSig1 *  BocPilotsig6
    prnSeq_pilot_FFT = np.conjugate(np.fft.fft(alpha*BocPilotSig1))
    prnSeq_data_FFT = np.conjugate(np.fft.fft(gamma*BocDataSig1))
    
    for i in range(0,N):
        Rxd = np.zeros(K1)
        Rxd_pilot = np.zeros(K1)
        Rxd_data = np.zeros(K1)
        non_coherent_prod_pilot = np.zeros(K1, dtype=np.complex_)
        non_coherent_prod_data = np.zeros(K1, dtype=np.complex_)
        
        for  a in range(0,non_coherent_integ):
            coherent_prod_pilot = np.zeros(K1, dtype = np.complex_)
            coherent_prod_data = np.zeros(K1, dtype = np.complex_)
            for b in range(0, coherent_integ):
                start = a*K1
                end = (a*K1)+(K1)
                x_iq = x[start:end]*np.exp(-1j*2*np.pi*(fSearch[i]+if_frequency)*t_subcarrier)
                XFFT = np.fft.fft(x_iq)
                YFFT_pilot = XFFT*prnSeq_pilot_FFT
                coherent_prod_pilot = coherent_prod_pilot + YFFT_pilot
                
                YFFT_data = XFFT*prnSeq_data_FFT
                coherent_prod_data = coherent_prod_data + YFFT_data

            non_coherent_prod_pilot =  (1/K1)*np.fft.ifft(coherent_prod_pilot)
            Rxd_pilot = Rxd_pilot + (np.abs(non_coherent_prod_pilot))**2
            
            non_coherent_prod_data =  (1/K1)*np.fft.ifft(coherent_prod_data)
            Rxd_data = Rxd_data + (np.abs(non_coherent_prod_data))**2
            
        Rxd = Rxd_pilot + Rxd_data
        
        dummy = np.copy(Rxd)
        maxIndex = np.argmax(Rxd)
        max_val = Rxd[maxIndex]
                
        #Compute Peak to noise ratio
        for ind in range(-19,18,1):
            index = (maxIndex + ind+ K1)%K1 # Make values 0 around one chip duration on either side of max value
            Rxd[index] = 0
        noise = (np.sum(Rxd))/(K1-36)
        p2n = max_val/noise   
        if( p2n > max_of_max ) :
            max_of_max = p2n
            fDev = fSearch[i]
            tau = maxIndex
            noise_maxP2n = noise
            maxPower_maxP2n = max_val

    if(max_of_max > threshold):
        return True, tau, fDev,max_of_max
    else:
        return False, 0, 0,max_of_max
