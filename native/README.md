<p align="center">
  <a href="https://github.com/yunjingyu/RiT-MTP"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/rit-dark.svg">
    <img src="../assets/rit-light.svg" width="300" alt="RiT-MTP">
  </picture></a><br>
  <a href="https://github.com/yunjingyu/RiT-MTP">https://github.com/yunjingyu/RiT-MTP</a>
</p>

# RiT-MTP 1.0

Qwen4-35B-A3B의 초안 헤드, 어휘 검색, 신뢰도 보정과 학습을 제공하는 C++20 / CUDA 라이브러리입니다. Windows x64, SM86, CUDA 13.2, MSVC 2022에서 빌드했습니다. 엔진과 별도로 빌드하고, 연결할 때 정적 라이브러리와 공개 헤더를 함께 사용합니다.

## 빌드

RiT-MTP 저장소의 native 폴더에서 실행합니다. CMake, Ninja, Python 3, CUDA와 MSVC x64 Build Tools가 필요합니다.

~~~powershell
.\build.cmd
~~~

설치 위치는 **build/install**입니다. 다른 CMake 프로젝트는 이 디렉터리를 CMAKE_PREFIX_PATH에 추가하고 CUDA를 활성화합니다.

~~~cmake
find_package(RiTMTP 1.0 CONFIG REQUIRED)
target_link_libraries(my_engine PRIVATE RiTMTP::rit_mtp)
~~~

Basalt Ogre에서는 RIT_MTP_PREFIX에 설치 디렉터리의 절대 경로를 지정합니다. 소스에서 연결할 때는 RIT_MTP_ROOT로 저장소 위치를 지정할 수 있습니다. 장기 학습 자료와 모델 가중치는 각 엔진이 관리합니다.

## 공개 인터페이스

| 파일 | 역할 |
|---|---|
| include/rit_mtp/head.hpp | 출력 헤드의 호환성, 버퍼 크기와 초안 생성 API를 제공합니다. |
| cuda/ | CUDA 실행 코드를 담고 있습니다. |
| include/rit_mtp/policy.hpp | 검증할 초안의 길이를 제안합니다. |
| include/rit_mtp/feedback.hpp | 본 모델이 확인한 제안을 기록합니다. |
| include/rit_mtp/answer.hpp | 답변 단위로 검증 결과를 반영합니다. |
| include/rit_mtp/profile.hpp | 모델별 프로필을 불러오고 저장합니다. |

## 호스트 연결

1. 모델별로 빈 프로필 폴더를 만듭니다. NumPy와 PyTorch를 설치하고 저장소 또는 SDK 루트에서 `python tools/index_pack.py MODEL.basalt PROFILE_DIR`를 실행합니다. 엔진의 작업 디렉터리로 해당 폴더를 지정하고 한 번에 하나의 프로세스만 프로필을 쓰도록 설정합니다.
2. q4_head2_bytes와 q4_head2_scratch_bytes로 버퍼를 잡고, q4_head2_pack으로 헤드를 준비합니다. q4_head2는 기존 호출 규격의 이름입니다. rm_arm과 rm_select로 슬롯을 연결하고 q4_head2_pick에 은닉 벡터와 CUDA 스트림을 넘깁니다.
3. 본 모델이 실제로 검증한 접두사와 처음 거절된 초안만 학습에 반영합니다. 뒤에 덧붙인 검색 토큰은 MTP의 제안 수에서 제외합니다. rm_after, rm_observe, rm_confirm에는 같은 단계의 값만 전달합니다.
4. 호스트에서 슬롯별 상태와 검증 비용을 관리합니다. 답변을 마치면 `rm_finish` 호출 후 모델별 프로필을 저장하고 `rm_end`로 해제합니다.
5. 본 모델의 검증과 토큰 확정, GPU 일정, KV 관리와 서버 운영은 호스트가 담당합니다.

## 확인 범위

RTX 3090에서 보관된 QB2 R8 입력 벡터 5,415개를 동일한 학습 자료로 재생했습니다. 기존 K4와 초안 ID, 신뢰도 비트, 생성·제출·접두사 판정이 모두 일치했습니다. 읽기 전용 검사로 학습 파일의 해시도 유지됐습니다. 전체 생성 속도와 품질은 측정하지 않았습니다.

## 이용 조건

[RiT-MTP Noncommercial Attribution License 1.0](../LICENSE)에 따라 비상업 목적으로 사용할 수 있습니다. 제공된 로고 원본과 위 저장소 주소를 함께 표시하세요. 상업 이용은 사전에 별도 서면 허가를 받아야 합니다. 재배포할 때는 이용 조건과 로고, 저작권과 외부 고지를 포함하고 수정 내역을 표시하세요.

[기반 코드 고지](../LICENSES/Basalt-MIT.txt) · [외부 라이선스](../THIRD_PARTY_LICENSES) · [배포 고지](https://github.com/yunjingyu/RiT-MTP/blob/v1.0.0/native/NOTICE)
