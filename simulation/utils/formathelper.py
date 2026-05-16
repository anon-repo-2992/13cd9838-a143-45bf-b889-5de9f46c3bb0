import numpy as np

class FormatHelper:
    """Class to help formating times"""
    def __init__(self):
        raise NotImplementedError("This is a static utility class and should not be instantiated.")
    
    @staticmethod
    def format_duration_min(x, _=None):
        """format time duration in s into minutes
        can also be used to just format any duration"""
        if np.isnan(x):
            return "NaN"
        return f"{x/60:.2f}"
    
    @staticmethod
    def format_duration_h(x, _=None):
        """format time duration in s into hours
        can also be used to just format any duration"""
        if np.isnan(x):
            return "NaN"
        return f"{x/(60*60):.2f}"
    
    @staticmethod
    def format_duration_min_s(x, _=None):
        """format time duration in s into minutes and seconds
        can also be used to just format any duration"""
        if np.isnan(x):
            return "NaN"
        minutes = int(x) // 60
        seconds = int(x) % 60
        return f'{minutes}min {seconds:02d}s'
    
    @staticmethod
    def format_time(x, _=None):
        """format time point in s into a clock format from the input
        can also be used to just format any duration"""
        if np.isnan(x):
            return "NaN"
        min_total = x/60
        h_total = min_total/60
        days = int(h_total//24) +1 #amount of days, start with day 1 because calendars where not made by computer scientists
        h = int(h_total % 24)
        m = int(min_total % 60)
        return f'{days} {h:02d}:{m:02d}'
    
    @staticmethod
    def format_time_precise(x, _=None):
        """format time point in s into a clock format from the input down to the second (without days)
        can also be used to just format any duration"""
        if np.isnan(x):
            return "NaN"
        min_total = x/60
        h_total = min_total/60
        h = int(h_total % 24)
        m = int(min_total % 60)
        s = int(x % 60)
        return f'{h:d}:{m:02d}:{s:02d}'
    
    @staticmethod
    def format_time_duration(x, _=None):
        """format time duration in s into a clock format from the input
        can also be used to just format any duration"""
        if np.isnan(x):
            return "NaN"
        min_total = x/60
        h_total = min_total/60
        days = int(h_total//24)
        h = int(h_total % 24)
        m = int(min_total % 60)
        return f'{days}d {h:02d}h {m:02d}min'