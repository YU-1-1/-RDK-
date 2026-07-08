from setuptools import setup, find_packages
import os

package_name = 'ai_decision_web'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'static'), 
         ['static/index.html']),
        (os.path.join('share', package_name, 'static', 'css'), 
         ['static/css/style.css']),
        (os.path.join('share', package_name, 'static', 'js'), 
         ['static/js/main.js']),
        (os.path.join('share', package_name, 'launch'), 
         ['launch/web_server.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='User',
    maintainer_email='user@example.com',
    description='Web interface for AI decision system',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'web_server = ai_decision_web.web_server:main',
            'grounding_sam_node = ai_decision_web.grounding_sam_node:main'
        ],
    },
)
