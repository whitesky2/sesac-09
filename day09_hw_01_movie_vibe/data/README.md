# 영화 데이터

`movies_2026.jsonl` 은 2026년에 개봉한 영화 87편입니다. 한 줄에 영화 하나가 JSON 으로 들어 있고, 인기순입니다. 고치지 않고 읽기만 합니다.

- 출처: TMDB API(The Movie Database). 강사가 2026-12-14 에 모았습니다.
- 모은 방법: 2026-01-01 부터 2026-12-31 사이에 대표 개봉한 영화 목록을 한국어로 5쪽 받고, 영화마다 상세 정보와 출연진을 받았습니다. 한국어 줄거리가 없는 영화는 뺐습니다.
- TMDB 고지: This product uses the TMDB API but is not endorsed or certified by TMDB.

| 필드 | 값 |
|---|---|
| `id` | TMDB 영화 번호(정수) |
| `title` | 한국어 제목 |
| `original_title` | 원래 제목 |
| `release_date` | 개봉일 "2026-MM-DD" |
| `genres` | 한국어 장르 이름 목록 |
| `runtime` | 상영 시간(분), 없으면 null |
| `vote_average` | 평점(0~10) |
| `vote_count` | 평점을 매긴 사람 수 |
| `original_language` | 원어 코드(예: ko, en, ja) |
| `directors` | 감독 이름 목록. 한글 표기가 있으면 한글, 없으면 영어나 원어 |
| `directors_original` | 감독 이름의 원래 표기 목록(`directors` 와 같은 순서) |
| `cast` | 출연 배우 앞 5명. 한글 표기가 있으면 한글, 없으면 영어나 원어 |
| `cast_original` | 출연 배우 이름의 원래 표기 목록(`cast` 와 같은 순서) |
| `overview` | 한국어 줄거리 |
| `poster_path` | 포스터 이미지 경로, 없으면 null. 주소는 https://image.tmdb.org/t/p/w500 뒤에 붙입니다 |
