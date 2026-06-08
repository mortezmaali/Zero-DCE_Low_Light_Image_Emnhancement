import numpy as np
import cv2

def isp_apply(image, bit_depth=16, black_level=4300, cfa_pattern='gbrg', wp =  [2.3, 1.0, 1.27], gamma=2.2):
    """
    Apply the image processing pipeline.
    output: [0, 1]
    """
    
    image = isp_black_level_correction(image, black_level)
    image = isp_demosaic_16bit(image, cfa_pattern).astype(np.float32)
    image = isp_white_balance(image, wp)
    image = image/(2.0**(bit_depth)-1)
    image = isp_digital_gain(image)
    image = isp_gamma(image, gamma) # [0, 1]

    return image




def isp_black_level_correction( image, black_level=4300):
    """
    Apply gamma correction to the image.
    """
    return np.maximum(image, black_level) - black_level

def isp_demosaic_16bit( bayer_16bit, cfa_pattern='rggb'):
        """
        Demosaic raw Bayer image to RGB
        
        Args:
            raw_image: Raw Bayer image
            
        Returns:
            Demosaiced RGB image
        """
        
        # OpenCV demosaicing
        if cfa_pattern == 'rggb':
            pattern = cv2.COLOR_BayerRG2RGB
        elif cfa_pattern == 'gbrg':
            pattern = cv2.COLOR_BayerBG2RGB
        elif cfa_pattern == 'grbg':
            pattern = cv2.COLOR_BayerGR2RGB
        elif cfa_pattern == 'bggr':
            pattern = cv2.COLOR_BayerBG2RGB
        else:
            raise ValueError(f"Unsupported Bayer pattern: {pattern}")
        
        rgb_image = cv2.cvtColor(bayer_16bit.astype(np.uint16), pattern)
        return rgb_image

def isp_digital_gain(rgb_linear, max_value=1.0):
    # Calculate average luminance
    luminance = 0.299 * rgb_linear[:, :, 0] + 0.587 * rgb_linear[:, :, 1] + 0.114 * rgb_linear[:, :, 2]
    average_luminance = np.mean(luminance)/max_value

    # Calculate exposure compensation
    exposure_compensation = max(1.0, 0.18 / average_luminance)

    return exposure_compensation * rgb_linear

def isp_white_balance(image, wp =  [2.3, 1.0, 1.27]):
    """
    Apply white balance to the image.
    """
    return image * wp


def isp_gamma( image, gamma=2.2):
    """
    Apply gamma correction to the image.
    """
    return image**(1.0/gamma)
